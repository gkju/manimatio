mod esdt;

use chrono::{Datelike, Local};
use std::sync::OnceLock;
use typst::diag::{FileError, FileResult};
use typst::foundations::{Bytes, Datetime, Dict, Str, Value};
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
    let opt = usvg::Options::default();
    
    let tree = match usvg::Tree::from_str(svg, &opt) {
        Ok(t) => t,
        Err(e) => {
            return ffi::RasterResult {
                width: 0, height: 0, data: vec![],
                error: format!("SVG parsing failed: {:?}", e),
            }
        }
    };

    // Standard SVG coordinates assume 96 pixels per inch
    let scale = dpi / 96.0;

    let w = (tree.size().width() * scale).ceil() as u32;
    let h = (tree.size().height() * scale).ceil() as u32;
    
    if w == 0 || h == 0 {
        return ffi::RasterResult {
            width: 0, height: 0, data: vec![],
            error: "Invalid SVG dimensions (0-width or 0-height)".to_string(),
        };
    }

    let mut pixmap = match tiny_skia::Pixmap::new(w, h) {
        Some(p) => p,
        None => return ffi::RasterResult { 
            width: 0, height: 0, data: vec![], 
            error: "Failed to allocate pixel map".to_string() 
        }
    };

    let transform = tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    let data = pixmap.take();

    ffi::RasterResult { width: w, height: h, data, error: String::new() }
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

fn json_to_value(v: serde_json::Value) -> Value {
    match v {
        serde_json::Value::Null => Value::None,
        serde_json::Value::Bool(b) => Value::Bool(b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Int(i)
            } else if let Some(f) = n.as_f64() {
                Value::Float(f)
            } else {
                Value::None
            }
        }
        serde_json::Value::String(s) => Value::Str(Str::from(s)),
        serde_json::Value::Array(a) => {
            let vec: Vec<Value> = a.into_iter().map(json_to_value).collect();
            Value::Array(typst::foundations::Array::from_iter(vec))
        }
        serde_json::Value::Object(map) => {
            let mut dict = Dict::new();
            for (k, v) in map {
                dict.insert(Str::from(k), json_to_value(v));
            }
            Value::Dict(dict)
        }
    }
}

fn json_to_dict(json_str: &str) -> Result<Dict, String> {
    let parsed: serde_json::Value = serde_json::from_str(json_str).map_err(|e| e.to_string())?;
    if let serde_json::Value::Object(map) = parsed {
        let mut dict = Dict::new();
        for (k, v) in map {
            dict.insert(Str::from(k), json_to_value(v));
        }
        Ok(dict)
    } else {
        Err("Root of parameters must be a JSON object map".to_string())
    }
}

fn get_fonts() -> &'static (FontBook, Vec<FontSlot>) {
    static FONTS: OnceLock<(FontBook, Vec<FontSlot>)> = OnceLock::new();
    FONTS.get_or_init(|| {
        let fonts = typst_kit::fonts::FontSearcher::new().search();
        (fonts.book, fonts.fonts)
    })
}

struct MemoryWorld {
    library: LazyHash<Library>,
    book: LazyHash<FontBook>,
    fonts: &'static [FontSlot],
    source: Source,
    main: FileId,
    package_storage: PackageStorage,
}

impl MemoryWorld {
    fn new(code: &str, inputs: Option<Dict>) -> Self {
        let mut lib_builder = Library::builder();
        if let Some(dict) = inputs {
            lib_builder = lib_builder.with_inputs(dict);
        }
        let library = LazyHash::new(lib_builder.build());

        let fonts_data = get_fonts();

        let main_id = FileId::new(None, VirtualPath::new("main.typ"));
        let source = Source::new(main_id, code.to_string());

        Self {
            library,
            book: LazyHash::new(fonts_data.0.clone()),
            fonts: fonts_data.1.as_slice(),
            source,
            main: main_id,
            package_storage: PackageStorage::new(None, None, Downloader::new("typst-cxx-bridge")),
        }
    }
}

impl World for MemoryWorld {
    fn library(&self) -> &LazyHash<Library> {
        &self.library
    }

    fn book(&self) -> &LazyHash<FontBook> {
        &self.book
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
        self.fonts.get(index).and_then(|slot| slot.get())
    }
}

pub fn render_typst_to_svg(code: &str) -> ffi::RenderResult {
    let world = MemoryWorld::new(code, None);

    match typst::compile::<typst::layout::PagedDocument>(&world).output {
        Ok(doc) => {
            if doc.pages.is_empty() {
                return ffi::RenderResult {
                    svg: String::new(),
                    error: String::new(),
                };
            }
            let svg = typst_svg::svg_frame(&doc.pages[0].frame);
            ffi::RenderResult {
                svg,
                error: String::new(),
            }
        }
        Err(errs) => ffi::RenderResult {
            svg: String::new(),
            error: format!("{:?}", errs),
        },
    }
}

pub fn layout_typst(code: &str) -> ffi::TypstLayoutResult {
    let world = MemoryWorld::new(code, None);

    match typst::compile::<typst::layout::PagedDocument>(&world).output {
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

    match typst::compile::<typst::layout::PagedDocument>(&world).output {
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
