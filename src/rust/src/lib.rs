mod esdt;

use chrono::{Datelike, Local};
use std::borrow::Cow;
use std::sync::LazyLock;
use typst::diag::{FileError, FileResult, SourceDiagnostic, SourceResult};
use typst::foundations::{Bytes, Datetime, Dict, Value};
use typst::layout::{Frame, PagedDocument};
use typst::syntax::{FileId, Source, VirtualPath};
use typst::text::{Font, FontBook};
use typst::utils::LazyHash;
use typst::{Library, LibraryExt, World};
use typst_kit::download::{DownloadState, Downloader, Progress};
use typst_kit::fonts::FontSlot;
use typst_kit::package::PackageStorage;
use resvg::{tiny_skia, usvg};

// Without a namespace, the generated header would declare these as global C++ names.
#[cxx::bridge(namespace = "manimatio::rust")]
pub mod ffi {
    struct Raster {
        width: u32,
        height: u32,
        data: Vec<u8>,
    }

    struct TypstPage {
        svg: String,
        width_pt: f64,
        height_pt: f64,
    }

    extern "Rust" {
        type TypstInputs;
        fn new_typst_inputs() -> Box<TypstInputs>;
        fn set_bool(self: &mut TypstInputs, name: &str, value: bool);
        fn set_int(self: &mut TypstInputs, name: &str, value: i64);
        fn set_float(self: &mut TypstInputs, name: &str, value: f64);
        fn set_text(self: &mut TypstInputs, name: &str, value: &str);
        fn set_json(self: &mut TypstInputs, name: &str, json: &str) -> Result<()>;
        fn layout_typst(code: &str, inputs: Box<TypstInputs>) -> Result<TypstPage>;
        // One compile for every page, e.g. one page per animation frame.
        fn layout_typst_pages(code: &str, inputs: Box<TypstInputs>) -> Result<Vec<TypstPage>>;

        // Encoded sRGB with premultiplied alpha. SVG coordinates use 96 px/in.
        fn rasterize_svg(svg: &str, dpi: f32) -> Result<Raster>;

        // The caller validates coverage (finite, in [0, 1], nonempty) and sizes every slice to
        // width * height. Distances are in pixels, negative inside the covered shape.
        fn compute_esdt(
            width: usize,
            height: usize,
            coverage: &[f32],
            distances: &mut [f32],
            color_sources: &mut [usize],
        );
    }
}

pub fn rasterize_svg(svg: &str, dpi: f32) -> Result<ffi::Raster, String> {
    // 64 Mi pixels is 256 MiB as RGBA8 here, but the C++ side keeps two float copies
    // (the Typst raster and the scene texture), about 2 GiB at the limit.
    const MAX_PIXELS: u64 = 64 * 1024 * 1024;
    let tree = usvg::Tree::from_str(svg, &usvg::Options::default())
        .map_err(|e| format!("SVG parsing failed: {e}"))?;

    // SVG uses 96 pixels per inch.
    let scale = dpi / 96.0;
    let width = (tree.size().width() * scale).ceil() as u32;
    let height = (tree.size().height() * scale).ceil() as u32;
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 {
        return Err("SVG raster has zero width or height".into());
    }
    if pixels > MAX_PIXELS {
        return Err(format!(
            "SVG raster at {dpi} DPI exceeds the {MAX_PIXELS} pixel limit ({width} x {height})"
        ));
    }

    let bytes = pixels as usize * 4;
    let mut data = Vec::new();
    data.try_reserve_exact(bytes)
        .map_err(|_| format!("Cannot allocate {bytes} bytes for the SVG raster"))?;
    data.resize(bytes, 0);
    // Nonzero sides within MAX_PIXELS are well inside tiny-skia's size limits.
    let mut pixmap = tiny_skia::PixmapMut::from_bytes(&mut data, width, height)
        .expect("the buffer matches the raster size");
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut pixmap);
    Ok(ffi::Raster { width, height, data })
}

pub fn compute_esdt(
    width: usize,
    height: usize,
    coverage: &[f32],
    distances: &mut [f32],
    color_sources: &mut [usize],
) {
    let offsets = esdt::signed_distances(width, height, coverage, distances);
    esdt::color_sources(width, height, coverage, &offsets, color_sources);
}

struct DummyProgress;
impl Progress for DummyProgress {
    fn print_start(&mut self) {}
    fn print_progress(&mut self, _: &DownloadState) {}
    fn print_finish(&mut self, _: &DownloadState) {}
}

struct FontCatalog {
    book: LazyHash<FontBook>,
    slots: Vec<FontSlot>,
}

static FONTS: LazyLock<FontCatalog> = LazyLock::new(|| {
    let fonts = typst_kit::fonts::FontSearcher::new().search();
    FontCatalog {
        book: LazyHash::new(fonts.book),
        slots: fonts.fonts,
    }
});

struct MemoryWorld {
    library: Cow<'static, LazyHash<Library>>,
    source: Source,
    main: FileId,
    package_storage: PackageStorage,
}

impl MemoryWorld {
    fn new(code: &str, inputs: Dict) -> Self {
        // Building a library is costly, so documents without inputs share one.
        static DEFAULT_LIBRARY: LazyLock<LazyHash<Library>> =
            LazyLock::new(|| LazyHash::new(Library::default()));
        let library = if inputs.is_empty() {
            Cow::Borrowed(&*DEFAULT_LIBRARY)
        } else {
            Cow::Owned(LazyHash::new(Library::builder().with_inputs(inputs).build()))
        };

        let main_id = FileId::new(None, VirtualPath::new("main.typ"));
        let source = Source::new(main_id, code.to_string());

        Self {
            library,
            source,
            main: main_id,
            package_storage: PackageStorage::new(None, None, Downloader::new("typst-cxx-bridge")),
        }
    }

    fn compile(&self) -> SourceResult<PagedDocument> {
        let document = typst::compile(self).output;
        // Drop entries unused for ten compilations so old captions don't fill the cache.
        comemo::evict(10);
        document
    }
}

impl World for MemoryWorld {
    fn library(&self) -> &LazyHash<Library> {
        &self.library
    }

    fn book(&self) -> &LazyHash<FontBook> {
        &FONTS.book
    }

    fn main(&self) -> FileId {
        self.main
    }

    fn source(&self, id: FileId) -> FileResult<Source> {
        if id == self.main {
            Ok(self.source.clone())
        } else {
            let bytes = self.file(id)?;
            let text = std::str::from_utf8(&bytes).map_err(|_| FileError::InvalidUtf8)?;
            Ok(Source::new(id, text.to_string()))
        }
    }

    fn file(&self, id: FileId) -> FileResult<Bytes> {
        if let Some(package) = id.package() {
            let mut progress = DummyProgress;
            let package_dir = self
                .package_storage
                .prepare_package(package, &mut progress)
                .map_err(|err| FileError::Other(Some(err.to_string().into())))?;

            let path = package_dir.join(id.vpath().as_rootless_path());
            let data = std::fs::read(&path).map_err(|err| match err.kind() {
                std::io::ErrorKind::NotFound => FileError::NotFound(path.into()),
                std::io::ErrorKind::PermissionDenied => FileError::AccessDenied,
                _ => FileError::Other(Some(err.to_string().into())),
            })?;

            return Ok(Bytes::new(data));
        }

        Err(FileError::NotFound(id.vpath().as_rootless_path().into()))
    }

    fn today(&self, _offset: Option<i64>) -> Option<Datetime> {
        let now = Local::now();
        Datetime::from_ymd(now.year(), now.month() as u8, now.day() as u8)
    }

    fn font(&self, index: usize) -> Option<Font> {
        FONTS.slots.get(index).and_then(|slot| slot.get())
    }
}

// The embedded compiler exposes this dictionary as sys.inputs.
pub struct TypstInputs(Dict);

pub fn new_typst_inputs() -> Box<TypstInputs> {
    Box::new(TypstInputs(Dict::new()))
}

impl TypstInputs {
    pub fn set_bool(&mut self, name: &str, value: bool) {
        self.0.insert(name.into(), Value::Bool(value));
    }

    pub fn set_int(&mut self, name: &str, value: i64) {
        self.0.insert(name.into(), Value::Int(value));
    }

    pub fn set_float(&mut self, name: &str, value: f64) {
        self.0.insert(name.into(), Value::Float(value));
    }

    pub fn set_text(&mut self, name: &str, value: &str) {
        self.0.insert(name.into(), Value::Str(value.into()));
    }

    pub fn set_json(&mut self, name: &str, json: &str) -> Result<(), String> {
        let value = serde_json::from_str(json).map_err(|err| format!("Input {name}: {err}"))?;
        self.0.insert(name.into(), value);
        Ok(())
    }
}

fn compile_document(code: &str, inputs: Box<TypstInputs>) -> Result<PagedDocument, String> {
    MemoryWorld::new(code, inputs.0).compile().map_err(|errs| describe(&errs))
}

fn page(frame: &Frame) -> ffi::TypstPage {
    ffi::TypstPage {
        svg: typst_svg::svg_frame(frame),
        width_pt: frame.width().to_pt(),
        height_pt: frame.height().to_pt(),
    }
}

pub fn layout_typst(code: &str, inputs: Box<TypstInputs>) -> Result<ffi::TypstPage, String> {
    // Typst always lays out at least one page; an empty document gets a blank one.
    Ok(page(&compile_document(code, inputs)?.pages[0].frame))
}

pub fn layout_typst_pages(code: &str, inputs: Box<TypstInputs>) -> Result<Vec<ffi::TypstPage>, String> {
    Ok(compile_document(code, inputs)?.pages.iter().map(|p| page(&p.frame)).collect())
}

// No line numbers: the C++ side prepends a page rule, which would shift them off the caller's source.
fn describe(errors: &[SourceDiagnostic]) -> String {
    errors
        .iter()
        .map(|diagnostic| {
            let mut text = diagnostic.message.to_string();
            for hint in &diagnostic.hints {
                text += "\nhint: ";
                text += hint;
            }
            text
        })
        .collect::<Vec<_>>()
        .join("\n")
}
