#pragma once
#include <algorithm>
#include <array>
#include <optional>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

namespace simulation {
inline void draw_tracking_graphics(cv::Mat & image, const nlohmann::json & overlay) {
  if (!overlay.contains("graphics")) return;
  for (const auto & graphic : overlay["graphics"]) {
    const auto rgb = graphic["color"].get<std::array<double, 3>>();
    const cv::Scalar color(rgb[2] * 255, rgb[1] * 255, rgb[0] * 255);
    std::optional<cv::Point> visible;
    for (const auto & segment : graphic["segments"]) {
      cv::Point a(cvRound(segment[0][0].get<double>()), cvRound(segment[0][1].get<double>()));
      cv::Point b(cvRound(segment[1][0].get<double>()), cvRound(segment[1][1].get<double>()));
      if (cv::clipLine(image.size(), a, b)) {
        cv::line(image, a, b, color, 2, cv::LINE_AA);
        if (!visible) visible = a;
      }
    }
    const auto label = graphic["label"].get<std::string>();
    if (!visible || label.empty()) continue;
    cv::Point anchor(cvRound(graphic["anchor"][0].get<double>()), cvRound(graphic["anchor"][1].get<double>()));
    if (!cv::Rect(0, 0, image.cols, image.rows).contains(anchor)) anchor = *visible;
    int baseline = 0;
    const auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
    anchor.x = std::clamp(anchor.x, 0, std::max(0, image.cols - size.width - 4));
    anchor.y = std::clamp(anchor.y - 10, size.height + 4, std::max(size.height + 4, image.rows - baseline - 4));
    cv::rectangle(image, anchor + cv::Point(-2, -size.height - 2),
      anchor + cv::Point(size.width + 2, baseline + 2), {0, 0, 0}, cv::FILLED);
    cv::putText(image, label, anchor, cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv::LINE_AA);
  }
}
} // namespace simulation
