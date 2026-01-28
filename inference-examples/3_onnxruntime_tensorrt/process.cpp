#include "process.hpp"

#include <cassert>
#include <numeric>
#include <iostream>
#include <filesystem>
#include <onnxruntime_cxx_api.h>
MyProcess::MyProcess(const std::string& model):m_model_name(model)
{
    for (auto x :Ort::GetAvailableProviders())
    {
        std::cout << x << std::endl;
    }
    std::cout << "<(*^_^*)> OnnxRuntime Inference Version: ["<< Ort::GetVersionString() << "] Created Successfully" << std::endl;

}
// 60ms
double MyProcess::process(const std::vector<float*> &input_datas,float* output_data){
    auto env = std::make_unique<Ort::Env>(OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,"onnxruntime_infer");
    auto session_options = std::make_unique<Ort::SessionOptions>();
    session_options->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    session_options->SetIntraOpNumThreads(1);
    OrtTensorRTProviderOptionsV2 *trt_options = nullptr;
    Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&trt_options));
    
    std::vector<const char*> keys = {
        "device_id",
        "trt_engine_cache_enable",
        "trt_engine_cache_path",
        "trt_extra_plugin_lib_paths"
    };
    std::filesystem::path current_path = std::filesystem::current_path();
    std::cout << current_path << std::endl;
    
    std::vector<const char*> values = {
        "0",
        "1",
        "D:\\workplace\\CPUorGPU_Infer\\build\\model\\tensorrt_model",
        "D:\\workplace\\WarpingSpade_SpeedTest\\plugins\\trt_plugins.dll"
    };
    Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptions(
        trt_options, 
        keys.data(), 
        values.data(), 
        keys.size()
    ));
    session_options->AppendExecutionProvider_TensorRT_V2(*trt_options);
    
    session_options->SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_DISABLE_ALL);

    std::wstring w_model_path = std::filesystem::path(std::u8string(m_model_name.begin(),m_model_name.end())).wstring();
    const ORTCHAR_T* model_path = w_model_path.c_str(); 

    auto session = std::make_unique<Ort::Session>(*env, model_path, *session_options);
    assert(session);

    auto mem_info = std::make_unique<Ort::MemoryInfo>(
            Ort::MemoryInfo::CreateCpu(
                OrtAllocatorType::OrtArenaAllocator, 
                OrtMemType::OrtMemTypeDefault
            )
        );
    assert(!mem_info);
    
    assert(session->GetInputNames().size() == 3);
    assert(session->GetOutputNames().size() == 1);

    //========================== 输入 ==========================
    assert(input_datas.size() == 3);//必须有3组数据
    std::vector<Ort::Value> input_tensors;
    std::vector<int64_t> feature_3d_dims{1,32,16,64,64};
    std::vector<int64_t> kp_driving_dims{1,21,3};
    std::vector<int64_t> kp_source_dims{1,21,3};
    int feature_3d_size = std::accumulate(feature_3d_dims.begin(), feature_3d_dims.end(), 1, std::multiplies<size_t>());
    int kp_driving_size = std::accumulate(kp_driving_dims.begin(), kp_driving_dims.end(), 1, std::multiplies<size_t>());
    int kp_source_size = std::accumulate(kp_source_dims.begin(), kp_source_dims.end(), 1, std::multiplies<size_t>());

    // feature_3d
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[0], feature_3d_size,
                feature_3d_dims.data(), feature_3d_dims.size()));
    // kp_driving
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[1], kp_driving_size,
                kp_driving_dims.data(), kp_driving_dims.size()));
    // kp_source
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[2], kp_source_size,
                kp_source_dims.data(), kp_source_dims.size()));

    //========================== 输出 ==========================
    std::vector<int64_t> out_dims{1,3,512,512};
    int out_dims_size = std::accumulate(out_dims.begin(), out_dims.end(), 1, std::multiplies<size_t>());
    std::vector<Ort::Value> output_tensors;
    output_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data, out_dims_size,
                out_dims.data(), out_dims.size())
            );
    //========================== 推理 ==========================
        
    std::vector<const char*> input_node_names{"feature_3d","kp_driving","kp_source"};
    std::vector<const char*> output_node_names{"out"};
    auto start = std::chrono::steady_clock::now();
    session->Run(Ort::RunOptions{nullptr}, 
        input_node_names.data(),
        input_tensors.data(), 
        input_tensors.size(), 
        output_node_names.data(),
        output_tensors.data(),
        output_tensors.size());
    auto end = std::chrono::steady_clock::now();
    // 清理 options
    Ort::GetApi().ReleaseTensorRTProviderOptions(trt_options);
    trt_options = nullptr;
    for (size_t i = 990; i < 1000; i++)
    {
        std::cout << *(output_data+i) << (i==999 ? "" : " | ");
    }
    std::cout << std::endl;
    std::cout << "Task: 3_onnxruntime_tensorrt Run Over ......" << std::endl;
    double cost_time = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    return cost_time;
}