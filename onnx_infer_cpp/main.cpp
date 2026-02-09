#include <iostream>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

static std::vector<std::string> load_labels(const std::string& path) {
    std::vector<std::string> labels;
    std::ifstream ifs(path);
    if (!ifs) return labels;

    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) labels.push_back(line);
    }
    return labels;
}

static std::string shape_to_string(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        s += std::to_string(shape[i]);
        if (i + 1 < shape.size()) s += ", ";
    }
    s += "]";
    return s;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: onnx_infer <model.onnx> <image_path>\n";
        return 1;
    }

    const std::string model_path_utf8 = argv[1];
    const std::string image_path = argv[2];

    std::cout << "Model: " << model_path_utf8 << "\n";
    std::cout << "Image: " << image_path << "\n";

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "inference");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

#ifdef _WIN32
    const std::wstring model_path_w(model_path_utf8.begin(), model_path_utf8.end());
    Ort::Session session(env, model_path_w.c_str(), session_options);
#else
    Ort::Session session(env, model_path_utf8.c_str(), session_options);
#endif
    std::cout << "Model loaded.\n";

    Ort::AllocatorWithDefaultOptions allocator;

    const size_t num_inputs = session.GetInputCount();
    std::vector<std::string> input_names_str;
    input_names_str.reserve(num_inputs);

    std::cout << "---- Model Inputs ----\n";
    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = session.GetInputNameAllocated(i, allocator);
        input_names_str.emplace_back(name.get());
        std::cout << "Input[" << i << "]: " << input_names_str.back() << "\n";
    }

    const size_t num_outputs = session.GetOutputCount();
    std::vector<std::string> output_names_str;
    output_names_str.reserve(num_outputs);

    std::cout << "---- Model Outputs ----\n";
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = session.GetOutputNameAllocated(i, allocator);
        output_names_str.emplace_back(name.get());
        std::cout << "Output[" << i << "]: " << output_names_str.back() << "\n";
    }

    const char* input_name  = input_names_str.empty()  ? "input"  : input_names_str[0].c_str();
    const char* output_name = output_names_str.empty() ? "output" : output_names_str[0].c_str();

    // labels.txt は exe の隣に置く（CMake の post-build でコピーされる想定）
    std::vector<std::string> labels = load_labels("labels.txt");
    if (labels.size() < 2) labels = {"defect", "good"};

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "Failed to read image: " << image_path << "\n";
        return 1;
    }

    // ここは学習側と一致してないと確率が張り付く
    const bool USE_RGB = true;
    const bool USE_IMAGENET_NORM = false;

    cv::resize(image, image, cv::Size(224, 224));
    image.convertTo(image, CV_32FC3, 1.0 / 255.0);

    if (USE_RGB) {
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    }

    if (USE_IMAGENET_NORM) {
        const float mean[3] = {0.485f, 0.456f, 0.406f};
        const float stdv[3] = {0.229f, 0.224f, 0.225f};

        for (int y = 0; y < image.rows; ++y) {
            for (int x = 0; x < image.cols; ++x) {
                auto& p = image.at<cv::Vec3f>(y, x);
                for (int c = 0; c < 3; ++c) {
                    p[c] = (p[c] - mean[c]) / stdv[c];
                }
            }
        }
    }

    std::vector<float> input_tensor_values;
    input_tensor_values.reserve(1 * 3 * 224 * 224);

    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < 224; ++y) {
            for (int x = 0; x < 224; ++x) {
                input_tensor_values.push_back(image.at<cv::Vec3f>(y, x)[c]);
            }
        }
    }

    const std::array<int64_t, 4> input_shape = {1, 3, 224, 224};

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        input_tensor_values.data(),
        input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );

    const char* input_names[] = { input_name };
    const char* output_names[] = { output_name };

    std::vector<Ort::Value> output_tensors;
    try {
        output_tensors = session.Run(
            Ort::RunOptions{nullptr},
            input_names,
            &input_tensor,
            1,
            output_names,
            1
        );
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 1;
    }

    if (output_tensors.empty()) {
        std::cerr << "No output tensors.\n";
        return 1;
    }

    Ort::Value& out0 = output_tensors.front();
    float* output = out0.GetTensorMutableData<float>();

    auto out_info = out0.GetTensorTypeAndShapeInfo();
    auto out_shape = out_info.GetShape();
    const size_t out_count = out_info.GetElementCount();

    std::cout << "Output shape: " << shape_to_string(out_shape) << "\n";
    std::cout << "Output elements: " << out_count << "\n";
    if (out_count < 2) {
        std::cerr << "ERROR: output elements < 2. This model output is not 2-class.\n";
        return 1;
    }

    float a = output[0];
    float b = output[1];

    auto is_prob = [](float x){ return x >= 0.0f && x <= 1.0f; };
    const bool looks_like_probs =
        is_prob(a) && is_prob(b) && std::fabs((a + b) - 1.0f) < 1e-3f;

    float p0, p1;
    if (looks_like_probs) {
        p0 = a; p1 = b;
    } else {
        const float m = std::max(a, b);
        const float exp0 = std::exp(a - m);
        const float exp1 = std::exp(b - m);
        const float sum  = exp0 + exp1;
        p0 = exp0 / sum;
        p1 = exp1 / sum;
    }

    const int best_idx = (p0 > p1) ? 0 : 1;
    const float confidence = std::max(p0, p1);

    auto pct = [](float p){ return p * 100.0f; };

    std::cout << "\nResult\n";
    std::cout << "  " << labels[0] << ": " << p0 << " (" << pct(p0) << "%)\n";
    std::cout << "  " << labels[1] << ": " << p1 << " (" << pct(p1) << "%)\n";
    std::cout << "Prediction: " << labels[best_idx] << "\n";
    std::cout << "Confidence: " << confidence << " (" << pct(confidence) << "%)\n";

    if (confidence > 0.999999f) {
        std::cout << "Note: confidence is extremely high. If it happens on many samples, check preprocess/labels.\n";
    }

    return 0;
}
