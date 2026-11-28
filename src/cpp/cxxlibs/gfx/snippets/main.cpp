#include <OpenImageIO/imageio.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

import gfx;

using namespace OIIO;
namespace fs = std::filesystem;

bool save_image(const std::string &filename, int width, int height,
                int channels, const uint8_t *data) {
  auto out = ImageOutput::create(filename);
  if (!out) {
    std::cerr << "Could not create output file: " << filename << std::endl;
    return false;
  }
  ImageSpec spec(width, height, channels, TypeDesc::UINT8);
  out->open(filename, spec);
  out->write_image(TypeDesc::UINT8, data);
  out->close();
  return true;
}

enum class Align { Center, TopLeft };

void calculate_offsets(int img_w, int img_h, int canvas_w, int canvas_h,
                       Align align, int &ox, int &oy) {
  if (align == Align::Center) {
    ox = (canvas_w - img_w) / 2;
    oy = (canvas_h - img_h) / 2;
  } else {
    ox = 0;
    oy = 0;
  }
}

// Places a bounded mono SDF onto a fixed sized canvas.
// Out-of-bounds areas are given a large positive distance.
std::vector<float> align_mono_sdf(const gfx::esdt::DistanceField &distances,
                                  int canvas_w, int canvas_h, Align align) {
  std::vector<float> canvas(canvas_w * canvas_h, 1000.0f);
  int img_w = distances.extent(1);
  int img_h = distances.extent(0);
  int ox, oy;
  calculate_offsets(img_w, img_h, canvas_w, canvas_h, align, ox, oy);

  for (int cy = 0; cy < canvas_h; ++cy) {
    for (int cx = 0; cx < canvas_w; ++cx) {
      int ix = cx - ox;
      int iy = cy - oy;

      if (ix >= 0 && ix < img_w && iy >= 0 && iy < img_h) {
        canvas[cy * canvas_w + cx] = distances[iy, ix];
      }
    }
  }
  return canvas;
}

// Place the color field independently of its distance field.
gfx::Image<gfx::encodings::SRGB> align_colors(const gfx::Image<gfx::encodings::SRGB> &colors, int canvas_w,
                                              int canvas_h, Align align) {
  gfx::Framebuffer<gfx::encodings::SRGB> canvas(canvas_w, canvas_h);
  int img_w = colors.width();
  int img_h = colors.height();
  int ox, oy;
  calculate_offsets(img_w, img_h, canvas_w, canvas_h, align, ox, oy);
  for (int cy = 0; cy < canvas_h; ++cy) {
    for (int cx = 0; cx < canvas_w; ++cx) {
      int ix = cx - ox;
      int iy = cy - oy;
      if (ix >= 0 && ix < img_w && iy >= 0 && iy < img_h)
        canvas.set(cy, cx, colors[iy, ix]);
    }
  }
  return std::move(canvas).freeze();
}

int main(int argc, char **argv) {
  const fs::path output = argc > 1 ? argv[1] : "build/frames/gfx-demo";
  fs::create_directories(output / "mono");
  fs::create_directories(output / "color");
  float target_dpi = 768.0f;
  const int CANVAS_W = 1920;
  const int CANVAS_H = 1080;

  int num_frames = 60;
  float crisp_aa_width = 1.0f;

  // ========================================================================
  // Grayscale/Alpha SDF Morphing
  // ========================================================================
  std::cout << "--- Generating Mono SDF Morphing ---" << std::endl;
  std::string typst_A_mono =
      "#set page(width: auto, height: auto, margin: 40pt)\n"
      "#text(size: 80pt, weight: \"bold\", fill: black)[Rust]";

  std::string typst_B_mono =
      "#set page(width: auto, height: auto, margin: 40pt)\n"
      "#text(size: 80pt, weight: \"bold\", fill: black)[C++]";

  auto raster_mono_A = gfx::typst(typst_A_mono).dpi(target_dpi).rgba();
  if (!raster_mono_A) {
    std::cerr << raster_mono_A.error().message << std::endl;
    return 1;
  }
  auto sdf_raw_A = gfx::esdt::alpha_sdf(*raster_mono_A);
  if (!sdf_raw_A) {
    std::cerr << "SDF A Error: " << sdf_raw_A.error() << std::endl;
    return 1;
  }

  auto raster_mono_B = gfx::typst(typst_B_mono).dpi(target_dpi).rgba();
  if (!raster_mono_B) {
    std::cerr << raster_mono_B.error().message << std::endl;
    return 1;
  }
  auto sdf_raw_B = gfx::esdt::alpha_sdf(*raster_mono_B);
  if (!sdf_raw_B) {
    std::cerr << "SDF B Error: " << sdf_raw_B.error() << std::endl;
    return 1;
  }

  auto sdf_mono_A =
      align_mono_sdf(*sdf_raw_A, CANVAS_W, CANVAS_H, Align::Center);
  auto sdf_mono_B =
      align_mono_sdf(*sdf_raw_B, CANVAS_W, CANVAS_H, Align::Center);

  size_t np_mono = CANVAS_W * CANVAS_H;
  std::vector<uint8_t> frame_buffer_mono(np_mono);

  for (int i = 0; i < num_frames; ++i) {
    float t = i / (float)(num_frames - 1);
    float smooth_t = t * t * (3.0f - 2.0f * t);

    for (size_t p = 0; p < np_mono; ++p) {
      float dist_A = sdf_mono_A[p];
      float dist_B = sdf_mono_B[p];

      float d_blend = dist_A * (1.0f - smooth_t) + dist_B * smooth_t;
      float alpha = 0.5f - (d_blend / crisp_aa_width);

      alpha = std::clamp(alpha, 0.0f, 1.0f);
      frame_buffer_mono[p] = static_cast<uint8_t>(alpha * 255.0f);
    }

    std::ostringstream name;
    name << "frame_" << std::setw(2) << std::setfill('0') << i << ".png";
    const std::string file = (output / "mono" / name.str()).string();
    save_image(file, CANVAS_W, CANVAS_H, 1, frame_buffer_mono.data());
    std::cout << "\rSaved " << file << std::flush;
  }
  std::cout << std::endl;

  // ========================================================================
  // RGBA Color-Propagated SDF Morphing
  // ========================================================================
  std::cout << "\n--- Generating RGBA Color SDF Morphing ---" << std::endl;

  std::string typst_A_color = R"(
#import "@preview/cetz:0.3.2"
#set page(width: auto, height: auto, margin: 40pt)
#cetz.canvas({
  import cetz.draw: *
  circle((0,0), radius: 1, fill: rgb("F74C00"), stroke: none)
})
)";

  std::string typst_B_color = R"(
#import "@preview/cetz:0.3.2"
#set page(width: auto, height: auto, margin: 40pt)
#cetz.canvas({
  import cetz.draw: *
  rect((-1, -1), (1, 1), fill: rgb("00599C"), stroke: none)
})
)";

  auto raster_color_A = gfx::typst(typst_A_color).dpi(target_dpi).rgba();
  auto raster_color_B = gfx::typst(typst_B_color).dpi(target_dpi).rgba();
  if (!raster_color_A || !raster_color_B) {
    std::cerr << (!raster_color_A ? raster_color_A.error().message
                                  : raster_color_B.error().message)
              << std::endl;
    return 1;
  }
  auto distances_A = gfx::esdt::distance_transform(*raster_color_A);
  auto distances_B = gfx::esdt::distance_transform(*raster_color_B);
  for (const auto *distances : {&distances_A, &distances_B}) {
    if (!*distances) {
      std::cerr << distances->error() << std::endl;
      return 1;
    }
  }
  auto colors_A = gfx::esdt::propagate_colors(*raster_color_A, *distances_A);
  auto colors_B = gfx::esdt::propagate_colors(*raster_color_B, *distances_B);
  for (const auto *colors : {&colors_A, &colors_B}) {
    if (!*colors) {
      std::cerr << colors->error() << std::endl;
      return 1;
    }
  }

  auto sdf_color_A =
      align_mono_sdf(distances_A->distances, CANVAS_W, CANVAS_H, Align::Center);
  auto sdf_color_B =
      align_mono_sdf(distances_B->distances, CANVAS_W, CANVAS_H, Align::Center);
  auto canvas_color_A =
      align_colors(*colors_A, CANVAS_W, CANVAS_H, Align::Center);
  auto canvas_color_B =
      align_colors(*colors_B, CANVAS_W, CANVAS_H, Align::Center);

  size_t np_color = CANVAS_W * CANVAS_H;
  std::vector<uint8_t> frame_buffer_color(np_color * 4);

  for (int i = 0; i < num_frames; ++i) {
    float t = i / (float)(num_frames - 1);
    float smooth_t = t * t * (3.0f - 2.0f * t);

    for (size_t p = 0; p < np_color; ++p) {
      size_t p4 = p * 4;

      const auto color_A = canvas_color_A[p / CANVAS_W, p % CANVAS_W];
      const auto color_B = canvas_color_B[p / CANVAS_W, p % CANVAS_W];
      float d_A = sdf_color_A[p];
      float d_B = sdf_color_B[p];

      float d_blend = d_A * (1.0f - smooth_t) + d_B * smooth_t;
      float alpha = std::clamp(0.5f - (d_blend / crisp_aa_width), 0.0f, 1.0f);

      float r_blend = color_A[0] * (1.0f - smooth_t) + color_B[0] * smooth_t;
      float g_blend = color_A[1] * (1.0f - smooth_t) + color_B[1] * smooth_t;
      float b_blend = color_A[2] * (1.0f - smooth_t) + color_B[2] * smooth_t;

      float rp = r_blend * alpha;
      float gp = g_blend * alpha;
      float bp = b_blend * alpha;

      frame_buffer_color[p4 + 0] =
          static_cast<uint8_t>(std::clamp(rp * 255.0f, 0.0f, 255.0f));
      frame_buffer_color[p4 + 1] =
          static_cast<uint8_t>(std::clamp(gp * 255.0f, 0.0f, 255.0f));
      frame_buffer_color[p4 + 2] =
          static_cast<uint8_t>(std::clamp(bp * 255.0f, 0.0f, 255.0f));
      frame_buffer_color[p4 + 3] =
          static_cast<uint8_t>(std::clamp(alpha * 255.0f, 0.0f, 255.0f));
    }

    std::ostringstream name;
    name << "frame_" << std::setw(2) << std::setfill('0') << i << ".png";
    const std::string file = (output / "color" / name.str()).string();
    save_image(file, CANVAS_W, CANVAS_H, 4, frame_buffer_color.data());
    std::cout << "\rSaved " << file << std::flush;
  }

  std::cout << "\nDemo completed!" << std::endl;
  return 0;
}