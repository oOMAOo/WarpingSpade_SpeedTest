#include "process.hpp"

#include <cassert>
#include <numeric>
#include <iostream>
#include <filesystem>
#include <map>
#include <onnxruntime_cxx_api.h>
#include "infer_math.hpp"
MyProcess::MyProcess(const std::string& model_S1,const std::string& model_S2,const std::string& model_S3):
                            m_model_name_S1(model_S1),m_model_name_S2(model_S2),m_model_name_S3(model_S3)
{
    for (size_t i = 0; i < 5; i++)
    {
        min_cost_times[i] = std::numeric_limits<double>::max();
        max_cost_times[i] = 0;
        sum_cost_times[i] = 0;
    }
    epoch = 0;
    for (auto x :Ort::GetAvailableProviders())
    {
        std::cout << x << std::endl;
    }
    std::cout << "<(*^_^*)> OnnxRuntime Inference Version: ["<< Ort::GetVersionString() << "] Created Successfully" << std::endl;

}
// 3833ms
double MyProcess::process(const std::vector<float*> &input_datas,float* output_data){
    ++epoch;
    auto env = std::make_unique<Ort::Env>(OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING,"onnxruntime_infer");
    auto session_options = std::make_unique<Ort::SessionOptions>();

    session_options->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    session_options->SetIntraOpNumThreads(1);
    
    std::unordered_map<std::string, std::string> options;
    options["device_type"] = "CPU";
    options["disable_dynamic_shapes"] = "true";
    options["cache_dir"] = "D:\\workplace\\CPUorGPU_Infer\\build\\model\\openvino_model";
    std::string config = R"({
    "CPU": {
            "INFERENCE_PRECISION_HINT": "f32"
    }
    })";
    options["load_config"] = config;
    std::cout << "OpenVINO device type is set to: " << options["device_type"] << std::endl;
    session_options->AppendExecutionProvider_OpenVINO_V2(options);
    
    session_options->SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    auto mem_info = std::make_unique<Ort::MemoryInfo>(
        Ort::MemoryInfo::CreateCpu(
            OrtAllocatorType::OrtArenaAllocator, 
            OrtMemType::OrtMemTypeDefault
        )
    );
    assert(!mem_info);
    using ModelNodeConfig = std::pair<const char*,std::vector<int64_t>>;

    //================================= Step1 =========================================
    std::wstring w_model_path_S1 = std::filesystem::path(std::u8string(m_model_name_S1.begin(),m_model_name_S1.end())).wstring();
    const ORTCHAR_T* model_path_S1 = w_model_path_S1.c_str(); 

    auto session_S1 = std::make_unique<Ort::Session>(*env, model_path_S1, *session_options);
    assert(session_S1);
    assert(session_S1->GetInputNames().size() == 3);
    assert(session_S1->GetOutputNames().size() == 4);
    
    //========================== 输入 ==========================
    std::vector<const char*> input_node_names_S1{"feature_3d","kp_driving","kp_source"};
    assert(input_datas.size() == session_S1->GetInputNames().size());//必须有3组数据
    std::vector<Ort::Value> input_tensors_S1;
    std::vector<int64_t> feature_3d_dims{1,32,16,64,64};
    std::vector<int64_t> kp_driving_dims{1,21,3};
    std::vector<int64_t> kp_source_dims{1,21,3};
    int feature_3d_size = std::accumulate(feature_3d_dims.begin(), feature_3d_dims.end(), 1, std::multiplies<size_t>());
    int kp_driving_size = std::accumulate(kp_driving_dims.begin(), kp_driving_dims.end(), 1, std::multiplies<size_t>());
    int kp_source_size = std::accumulate(kp_source_dims.begin(), kp_source_dims.end(), 1, std::multiplies<size_t>());

    // feature_3d
    input_tensors_S1.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[0], feature_3d_size,
                feature_3d_dims.data(), feature_3d_dims.size()));
    // kp_driving
    input_tensors_S1.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[1], kp_driving_size,
                kp_driving_dims.data(), kp_driving_dims.size()));
    // kp_source
    input_tensors_S1.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[2], kp_source_size,
                kp_source_dims.data(), kp_source_dims.size()));
    //========================== 输出 ==========================
    std::vector<ModelNodeConfig> output_config_S1;
    output_config_S1.emplace_back(ModelNodeConfig(
        "/dense_motion_network/Reshape_3_output_0",{22,4,16,64,64}
    ));
    output_config_S1.emplace_back(ModelNodeConfig(
        "/dense_motion_network/Reshape_4_output_0",{22,16,64,64,3}
    ));
    output_config_S1.emplace_back(ModelNodeConfig(
        "/dense_motion_network/Sub_3_output_0",{1,21,16,64,64}
    ));
    output_config_S1.emplace_back(ModelNodeConfig(
        "/dense_motion_network/Concat_1_output_0",{1,22,16,64,64,3}
    ));
    std::vector<Ort::Value> output_tensors_S1;
    std::vector<const char*> output_node_names_S1;
    float** output_data_S1 = new float*[output_config_S1.size()];
    for (size_t i = 0; i < output_config_S1.size(); i++)
    {
        const ModelNodeConfig& node_config = output_config_S1[i];
        int dims_size = std::accumulate(node_config.second.begin(), node_config.second.end(), 1, std::multiplies<size_t>());
        output_data_S1[i] = new float[dims_size];
        output_tensors_S1.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data_S1[i], dims_size,
                node_config.second.data(), node_config.second.size())
            );
        output_node_names_S1.push_back(node_config.first);
    }
    //========================== 推理 ==========================
    auto start = std::chrono::steady_clock::now();
    session_S1->Run(Ort::RunOptions{nullptr}, 
        input_node_names_S1.data(),
        input_tensors_S1.data(), 
        input_tensors_S1.size(), 
        output_node_names_S1.data(),
        output_tensors_S1.data(),
        output_tensors_S1.size());
    auto end = std::chrono::steady_clock::now();
    double cost_time_0 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    min_cost_times[0] = std::min(min_cost_times[0],cost_time_0);
    max_cost_times[0] = std::max(max_cost_times[0],cost_time_0);
    sum_cost_times[0] += cost_time_0 ;
    
    //================================= Step2 =========================================
    std::wstring w_model_path_S2 = std::filesystem::path(std::u8string(m_model_name_S2.begin(),m_model_name_S2.end())).wstring();
    const ORTCHAR_T* model_path_S2 = w_model_path_S2.c_str(); 

    auto session_S2 = std::make_unique<Ort::Session>(*env, model_path_S2, *session_options);
    assert(session_S2);
    assert(session_S2->GetInputNames().size() == 3);
    assert(session_S2->GetOutputNames().size() == 2);
    
    //========================== 输入 ==========================
    std::vector<const char*> input_node_names_S2{"/dense_motion_network/GridSample_output_0",output_config_S1[2].first,output_config_S1[3].first};
    assert(input_node_names_S2.size() == session_S2->GetInputNames().size());//必须有3组数据
    
    std::vector<int64_t> GridSample_S2_dims{22,4,16,64,64};
    std::vector<int64_t> Sub_3_dims = output_config_S1[2].second;
    std::vector<int64_t> Concat_1_dims = output_config_S1[3].second;
    int GridSample_S2_size = std::accumulate(GridSample_S2_dims.begin(), GridSample_S2_dims.end(), 1, std::multiplies<size_t>());
    int Sub_3_size = std::accumulate(Sub_3_dims.begin(), Sub_3_dims.end(), 1, std::multiplies<size_t>());
    int Concat_1_size = std::accumulate(Concat_1_dims.begin(), Concat_1_dims.end(), 1, std::multiplies<size_t>());
    
    InferMath::Tensor3D GridSample_input_S2(22,4,16,64,64);
    GridSample_input_S2.setData(output_data_S1[0],22*4*16*64*64);
    InferMath::Grid3D GridSample_grid_S2(22,16,64,64);
    GridSample_grid_S2.setData(output_data_S1[1],22*16*64*64*3);
    start = std::chrono::steady_clock::now();
    InferMath::Tensor3D GridSample_output_S2 = InferMath::mathGridsample3D(GridSample_input_S2,GridSample_grid_S2,false);
    end = std::chrono::steady_clock::now();
    double cost_time_1 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_1;
    min_cost_times[1] = std::min(min_cost_times[1],cost_time_1);
    max_cost_times[1] = std::max(max_cost_times[1],cost_time_1);
    sum_cost_times[1] += cost_time_1 ;
    assert(GridSample_output_S2.size() == GridSample_S2_size);
    
    std::vector<Ort::Value> input_tensors_S2;
    // /dense_motion_network/GridSample_output_0
    input_tensors_S2.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, GridSample_output_S2.ptr(), GridSample_S2_size,
                GridSample_S2_dims.data(), GridSample_S2_dims.size()));
    // /dense_motion_network/Sub_3_output_0
    input_tensors_S2.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data_S1[2], Sub_3_size,
                Sub_3_dims.data(), Sub_3_dims.size()));
    // /dense_motion_network/Concat_1_output_0
    input_tensors_S2.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data_S1[3], Concat_1_size,
                Concat_1_dims.data(), Concat_1_dims.size()));
    //========================== 输出 ==========================
    std::vector<ModelNodeConfig> output_config_S2;
    output_config_S2.emplace_back(ModelNodeConfig(
        "/dense_motion_network/hourglass/decoder/Relu_output_0",{1,142,16,64,64}
    ));
    output_config_S2.emplace_back(ModelNodeConfig(
        "/dense_motion_network/Transpose_1_output_0",{1,16,64,64,3}
    ));

    std::vector<Ort::Value> output_tensors_S2;
    std::vector<const char*> output_node_names_S2;
    float** output_data_S2 = new float*[output_config_S2.size()];
    for (size_t i = 0; i < output_config_S2.size(); i++)
    {
        const ModelNodeConfig& node_config = output_config_S2[i];
        int dims_size = std::accumulate(node_config.second.begin(), node_config.second.end(), 1, std::multiplies<size_t>());
        output_data_S2[i] = new float[dims_size];
        output_tensors_S2.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data_S2[i], dims_size,
                node_config.second.data(), node_config.second.size())
            );
        output_node_names_S2.push_back(node_config.first);
    }
    //========================== 推理 ==========================
    start = std::chrono::steady_clock::now();
    session_S2->Run(Ort::RunOptions{nullptr}, 
        input_node_names_S2.data(),
        input_tensors_S2.data(), 
        input_tensors_S2.size(), 
        output_node_names_S2.data(),
        output_tensors_S2.data(),
        output_tensors_S2.size());
    end = std::chrono::steady_clock::now();
    double cost_time_2 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_2;
    min_cost_times[2] = std::min(min_cost_times[2],cost_time_2);
    max_cost_times[2] = std::max(max_cost_times[2],cost_time_2);
    sum_cost_times[2] += cost_time_2 ;
    
    //使用完毕->释放第一阶段输出内存
    for (size_t i = 0; i < output_config_S1.size(); i++)
    {
        delete[] output_data_S1[i];
        output_data_S1[i] = nullptr;
    }
    delete[] output_data_S1;
    output_data_S1 = nullptr;
    

    //================================= Step3 =========================================
    std::wstring w_model_path_S3 = std::filesystem::path(std::u8string(m_model_name_S3.begin(),m_model_name_S3.end())).wstring();
    const ORTCHAR_T* model_path_S3 = w_model_path_S3.c_str(); 

    auto session_S3 = std::make_unique<Ort::Session>(*env, model_path_S3, *session_options);
    assert(session_S3);
    assert(session_S3->GetInputNames().size() == 2);
    assert(session_S3->GetOutputNames().size() == 1);
    
    //========================== 输入 ==========================
    std::vector<const char*> input_node_names_S3{output_config_S2[0].first,"/GridSample_output_0"};
    assert(input_node_names_S3.size() == session_S3->GetInputNames().size());//必须有3组数据
    
    std::vector<int64_t> Relu_dims = output_config_S2[0].second;
    std::vector<int64_t> GridSample_S3_dims{1,32,16,64,64};
    
    int Relu_dims_size = std::accumulate(Relu_dims.begin(), Relu_dims.end(), 1, std::multiplies<size_t>());
    int GridSample_S3_size = std::accumulate(GridSample_S3_dims.begin(), GridSample_S3_dims.end(), 1, std::multiplies<size_t>());
    
    InferMath::Tensor3D GridSample_input_S3(1,32,16,64,64);
    GridSample_input_S3.setData(input_datas[0],feature_3d_size);
    InferMath::Grid3D GridSample_grid_S3(1,16,64,64);
    GridSample_grid_S3.setData(output_data_S2[1],1*16*64*64*3);
    start = std::chrono::steady_clock::now();
    InferMath::Tensor3D GridSample_output_S3 = InferMath::mathGridsample3D(GridSample_input_S3,GridSample_grid_S3,false);
    end = std::chrono::steady_clock::now();
    double cost_time_3 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_3;
    min_cost_times[3] = std::min(min_cost_times[3],cost_time_3);
    max_cost_times[3] = std::max(max_cost_times[3],cost_time_3);
    sum_cost_times[3] += cost_time_3;
    assert(GridSample_output_S3.size() == GridSample_S3_size);
    
    std::vector<Ort::Value> input_tensors_S3;
    // /dense_motion_network/hourglass/decoder/Relu_output_0
    input_tensors_S3.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data_S2[0], Relu_dims_size,
                Relu_dims.data(), Relu_dims.size()));
    // /GridSample_output_0
    input_tensors_S3.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, GridSample_output_S3.ptr(), GridSample_S3_size,
                GridSample_S3_dims.data(), GridSample_S3_dims.size()));

    //========================== 输出 ==========================

    std::vector<Ort::Value> output_tensors_S3;
    std::vector<const char*> output_node_names_S3{"out"};
    std::vector<int64_t> out_dims{1,3,512,512};
    int out_dims_size = std::accumulate(out_dims.begin(), out_dims.end(), 1, std::multiplies<size_t>());
    output_tensors_S3.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data, out_dims_size,
                out_dims.data(), out_dims.size())
            );

    //========================== 推理 ==========================
    start = std::chrono::steady_clock::now();
    session_S3->Run(Ort::RunOptions{nullptr}, 
        input_node_names_S3.data(),
        input_tensors_S3.data(), 
        input_tensors_S3.size(), 
        output_node_names_S3.data(),
        output_tensors_S3.data(),
        output_tensors_S3.size());
    end = std::chrono::steady_clock::now();
    double cost_time_4 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_4;
    min_cost_times[4] = std::min(min_cost_times[4],cost_time_4);
    max_cost_times[4] = std::max(max_cost_times[4],cost_time_4);
    sum_cost_times[4] += cost_time_4;
    std::cout << "Task: 4_onnxruntime_openvino Run Over ......" << std::endl;
    for (size_t i = 0; i < 5; i++)
    {
        std::cout << "===================== State:" << i << " =======================" << std::endl;
        std::cout << "Min:" << min_cost_times[i] << std::endl;
        std::cout << "Max:" << max_cost_times[i] << std::endl;
        std::cout << "Avg:" << sum_cost_times[i] / epoch << std::endl;
    }

    for (size_t i = 990; i < 1000; i++)
    {
        std::cout << *(output_data+i) << (i==999 ? "" : " | ");
    }
    std::cout << std::endl;
    //使用完毕->释放第二阶段输出内存
    for (size_t i = 0; i < output_config_S2.size(); i++)
    {
        if(output_data_S2[i]){
            delete[] output_data_S2[i];
            output_data_S2[i] = nullptr;
        }
    }
    if(output_data_S2){
        delete[] output_data_S2;
        output_data_S2 = nullptr;
    }

    
    return cost_time_0;
}

MyProcess::~MyProcess(){
    delete min_cost_times;
    delete max_cost_times;
    delete sum_cost_times;
}