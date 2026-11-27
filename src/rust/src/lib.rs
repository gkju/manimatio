mod esdt;

use chrono::{Datelike, Local};
use std::borrow::Cow;
use std::sync::LazyLock;
use typst::diag::{FileError, FileResult, SourceResult};
use typst::foundations::{Bytes, Datetime, Dict, Value};
use typst::layout::PagedDocument;
use typst::syntax::{FileId, Source, VirtualPath};
use typst::text::{Font, FontBook};
use typst::utils::LazyHash;
use typst::{Library, LibraryExt, World};
use typst_kit::download::{DownloadState, Downloader, Progress};
use typst_kit::fonts::FontSlot;
use typst_kit::package::PackageStorage;
use resvg::{tiny_skia, usvg};

#[cxx::bridge]
pub mod ffi {
    struct RenderResult {
        svg: String,
        error: String,
    }

    struct SvgSequenceResult {
        svgs: Vec<String>,
        error: String,
    }

    struct RasterResult {
        width: u32,
        height: u32,
        data: Vec<u8>,
        error: String,
    }

    struct RasterResultF32 {
        width: u32,
        height: u32,
        data: Vec<f32>,
        error: String,
    }

    struct DistanceTransformResult {
        distances: Vec<f32>,
        color_sources: Vec<usize>,
        error: String,
    }

    struct TypstLayoutResult {
        svg: String,
        width_pt: f64,
        height_pt: f64,
        error: String,
    }

    extern "Rust" {
        fn render_typst_to_svg(code: &str) -> RenderResult;
        fn layout_typst(code: &str) -> TypstLayoutResult;
        type TypstInputs;
        fn new_typst_inputs() -> Box<TypstInputs>;
        fn utf8_character(codepoint: u32) -> Result<String>;
        fn set_bool(self: &mut TypstInputs, name: &str, value: bool);
        fn set_int(self: &mut TypstInputs, name: &str, value: i64);
        fn set_float(self: &mut TypstInputs, name: &str, value: f64);
        fn set_text(self: &mut TypstInputs, name: &str, value: &str);
        fn set_json(self: &mut TypstInputs, name: &str, json: &str) -> Result<()>;
        fn layout_typst_with_inputs(code: &str, inputs: &TypstInputs) -> TypstLayoutResult;
        fn render_typst_sequence(template_code: &str, params_json: &str) -> SvgSequenceResult;

        // Encoded sRGB with premultiplied alpha. SVG coordinates use 96 px/in.
        fn rasterize_svg(svg: &str, dpi: f32) -> RasterResult;

        // ESDT distances are in pixels, negative inside the covered shape.
        fn compute_esdt_alpha(width: u32, height: u32, alpha: &[f32]) -> RasterResultF32;
        // Retain source pixel indices to reuse the same transform for color extension.
        fn compute_esdt(width: u32, height: u32, alpha: &[f32]) -> DistanceTransformResult;
    }
}

pub fn rasterize_svg(svg: &str, dpi: f32) -> ffi::RasterResult {
    const MAX_PIXELS: u64 = 64 * 1024 * 1024; // 256 MiB of RGBA8 per raster.
    let error = |message| ffi::RasterResult {
        width: 0,
        height: 0,
        data: Vec::new(),
        error: message,
    };
    if !dpi.is_finite() || dpi <= 0.0 {
        return error("DPI must be finite and positive".into());
    }
    let tree = match usvg::Tree::from_str(svg, &usvg::Options::default()) {
        Ok(tree) => tree,
        Err(e) => return error(format!("SVG parsing failed: {e}")),
    };

    // SVG uses 96 pixels per inch.
    let scale = dpi / 96.0;
    let width = (tree.size().width() * scale).ceil() as u32;
    let height = (tree.size().height() * scale).ceil() as u32;
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 {
        return error("SVG raster has zero width or height".into());
    }
    if pixels > MAX_PIXELS {
        return error(format!(
            "SVG raster at {dpi} DPI exceeds the {MAX_PIXELS} pixel limit ({width} x {height})"
        ));
    }

    let bytes = pixels as usize * 4;
    let mut data = Vec::new();
    if data.try_reserve_exact(bytes).is_err() {
        return error(format!("Cannot allocate {bytes} bytes for the SVG raster"));
    }
    data.resize(bytes, 0);
    let Some(mut pixmap) = tiny_skia::PixmapMut::from_bytes(&mut data, width, height) else {
        return error("Unsupported SVG raster dimensions".into());
    };
    let transform = tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, transform, &mut pixmap);

    ffi::RasterResult {
        width,
        height,
        data,
        error: String::new(),
    }
}

fn valid_coverage(width: u32, height: u32, alpha: &[f32]) -> bool {
    width > 0
        && height > 0
        && (width as usize).checked_mul(height as usize) == Some(alpha.len())
        && alpha
            .iter()
            .all(|a| a.is_finite() && (0.0..=1.0).contains(a))
}

pub fn compute_esdt_alpha(width: u32, height: u32, alpha: &[f32]) -> ffi::RasterResultF32 {
    if !valid_coverage(width, height, alpha) {
        return ffi::RasterResultF32 {
            width: 0,
            height: 0,
            data: vec![],
            error: "Expected finite coverage in [0, 1] matching nonempty dimensions".into(),
        };
    }
    let sdf = esdt::compute_sdf(width as usize, height as usize, alpha);
    ffi::RasterResultF32 {
        width,
        height,
        data: sdf,
        error: String::new(),
    }
}

pub fn compute_esdt(width: u32, height: u32, alpha: &[f32]) -> ffi::DistanceTransformResult {
    if !valid_coverage(width, height, alpha) {
        return ffi::DistanceTransformResult {
            distances: vec![],
            color_sources: vec![],
            error: "Expected finite coverage in [0, 1] matching nonempty dimensions".into(),
        };
    }
    let core = esdt::compute_esdt_core(width as usize, height as usize, alpha);
    let color_sources = esdt::color_sources(width as usize, height as usize, alpha, &core);
    ffi::DistanceTransformResult {
        distances: core.sdf,
        color_sources,
        error: String::new(),
    }
}

struct DummyProgress;
impl Progress for DummyProgress {
    fn print_start(&mut self) {}
    fn print_progress(&mut self, _: &DownloadState) {}
    fn print_finish(&mut self, _: &DownloadState) {}
}

fn json_to_dict(json: &str) -> Result<Dict, String> {
    match serde_json::from_str::<Value>(json).map_err(|err| err.to_string())? {
        Value::Dict(dict) => Ok(dict),
        _ => Err("Root of parameters must be a JSON object map".to_string()),
    }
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
    fn new(code: &str, inputs: Option<Dict>) -> Self {
        static DEFAULT_LIBRARY: LazyLock<LazyHash<Library>> =
            LazyLock::new(|| LazyHash::new(Library::default()));
        let library = match inputs {
            Some(dict) if !dict.is_empty() => {
                Cow::Owned(LazyHash::new(Library::builder().with_inputs(dict).build()))
            }
            _ => Cow::Borrowed(&*DEFAULT_LIBRARY),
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

pub fn render_typst_to_svg(code: &str) -> ffi::RenderResult {
    let page = layout_typst(code);
    ffi::RenderResult { svg: page.svg, error: page.error }
}

pub fn layout_typst(code: &str) -> ffi::TypstLayoutResult {
    layout_first_page(code, None)
}

// The embedded compiler exposes this dictionary as sys.inputs.
pub struct TypstInputs(Dict);

pub fn new_typst_inputs() -> Box<TypstInputs> {
    Box::new(TypstInputs(Dict::new()))
}

pub fn utf8_character(codepoint: u32) -> Result<String, String> {
    char::from_u32(codepoint)
        .map(|ch| ch.to_string())
        .ok_or_else(|| format!("Invalid Unicode scalar value U+{codepoint:04X}"))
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

pub fn layout_typst_with_inputs(code: &str, inputs: &TypstInputs) -> ffi::TypstLayoutResult {
    layout_first_page(code, Some(inputs.0.clone()))
}

fn layout_first_page(code: &str, inputs: Option<Dict>) -> ffi::TypstLayoutResult {
    let world = MemoryWorld::new(code, inputs);

    match world.compile() {
        Ok(doc) => {
            if doc.pages.is_empty() {
                return ffi::TypstLayoutResult {
                    svg: String::new(),
                    width_pt: 0.0,
                    height_pt: 0.0,
                    error: String::new(),
                };
            }

            let frame = &doc.pages[0].frame;
            ffi::TypstLayoutResult {
                svg: typst_svg::svg_frame(frame),
                width_pt: frame.width().to_pt(),
                height_pt: frame.height().to_pt(),
                error: String::new(),
            }
        }
        Err(errs) => ffi::TypstLayoutResult {
            svg: String::new(),
            width_pt: 0.0,
            height_pt: 0.0,
            error: format!("{:?}", errs),
        },
    }
}

pub fn render_typst_sequence(template_code: &str, params_json: &str) -> ffi::SvgSequenceResult {
    let inputs = match json_to_dict(params_json) {
        Ok(d) => d,
        Err(e) => {
            return ffi::SvgSequenceResult {
                svgs: vec![],
                error: e,
            }
        }
    };

    let world = MemoryWorld::new(template_code, Some(inputs));

    match world.compile() {
        Ok(doc) => {
            let svgs: Vec<String> = doc.pages.iter().map(|page| typst_svg::svg_frame(&page.frame)).collect();
            ffi::SvgSequenceResult {
                svgs,
                error: String::new(),
            }
        }
        Err(errs) => ffi::SvgSequenceResult {
            svgs: vec![],
            error: format!("{:?}", errs),
        },
    }
}
