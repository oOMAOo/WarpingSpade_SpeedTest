#include "process.hpp"

#include <cassert>
#include <numeric>
#include <iostream>
#include <openvino/frontend/extension.hpp>
#include "openvino_plugins\addgridsamplePlugin\addgridsampleplugin.hpp"
#include "infer_math.hpp"
#define MYASSERT()
MyProcess::MyProcess(const std::string& model_S1,const std::string& model_S2,const std::string& model_S3):
                            m_model_name_S1(model_S1),m_model_name_S2(model_S2),m_model_name_S3(model_S3)
{
    m_core = std::make_unique<ov::Core>(ov::Core());
    for (size_t i = 0; i < 5; i++)
    {
        min_cost_times[i] = std::numeric_limits<double>::max();
        max_cost_times[i] = 0;
        sum_cost_times[i] = 0;
    }
    epoch = 0;
    
    // 获取可用设备
    std::vector<std::string> devices = m_core->get_available_devices();

    // 检查是否有可用设备
    if (devices.empty()) {
        std::cout << "<(E`_`E)> Error: Can't find any available device to support OpenVino..." <<std::endl;
        throw std::runtime_error("No OpenVINO devices available");
    }

    m_device = "CPU";
    // 优先选择 GPU，找到了可用的GPU就设置为GPU
    if (std::find(devices.begin(), devices.end(), "GPU") != devices.end()) {
        m_device = "GPU";
    }
    //设置openvino缓存路径 存储插件缓存数据
    m_core->set_property(
        m_device,
        ov::cache_dir("OpenVinoCache_" + m_device)
        // ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT)
        // ov::inference_num_threads(8)
    );

    std::cout << ov::get_openvino_version() << std::endl;
    std::cout << std::format("OpenVino[{}] Inference Created Successfully\n", m_device);
}

double MyProcess::process(const std::vector<float*> &input_datas,float* output_data){
//================================= Step1 =========================================
    ++epoch;
    auto model_S1 = m_core->read_model(m_model_name_S1);

    assert(model_S1->inputs().size() == 3);
    assert(model_S1->outputs().size() == 4);

    auto compiled_model_S1 = std::make_unique<ov::CompiledModel>(m_core->compile_model(model_S1, m_device));
    auto infer_request_S1 = std::make_unique<ov::InferRequest>(compiled_model_S1->create_infer_request());
    //========================== 输入 ==========================
    const std::vector<const char*> input_node_names_S1{
        "feature_3d",
        "kp_driving",
        "kp_source"
    };
    const std::vector<size_t> feature_3d_dims{1,32,16,64,64};
    const std::vector<size_t> kp_driving_dims{1,21,3};
    const std::vector<size_t> kp_source_dims{1,21,3};
    for (int i = 0; i < model_S1->inputs().size(); i++)
    {
        assert(model_S1->input(i).get_any_name().c_str() == input_node_names_S1[i]);
    }
    ov::Tensor feature_3d_tensor(ov::element::f32, ov::Shape(feature_3d_dims), input_datas[0]);
    ov::Tensor kp_driving_tensor(ov::element::f32, ov::Shape(kp_driving_dims), input_datas[1]);
    ov::Tensor kp_source_tensor(ov::element::f32, ov::Shape(kp_source_dims), input_datas[2]);
    infer_request_S1->set_input_tensor(0,feature_3d_tensor);
    infer_request_S1->set_input_tensor(1,kp_driving_tensor);
    infer_request_S1->set_input_tensor(2,kp_source_tensor);

    //========================== 推理 ==========================
    auto start = std::chrono::steady_clock::now();
    infer_request_S1->infer();
    auto end = std::chrono::steady_clock::now();
    double cost_time_0 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    min_cost_times[0] = std::min(min_cost_times[0],cost_time_0);
    max_cost_times[0] = std::max(max_cost_times[0],cost_time_0);
    sum_cost_times[0] += cost_time_0 ;
//================================= Step2 =========================================
    auto model_S2 = m_core->read_model(m_model_name_S2);

    assert(model_S2->inputs().size() == 3);
    assert(model_S2->outputs().size() == 2);

    auto compiled_model_S2 = std::make_unique<ov::CompiledModel>(m_core->compile_model(model_S2, m_device));
    auto infer_request_S2 = std::make_unique<ov::InferRequest>(compiled_model_S2->create_infer_request());

    //========================== 输入 ==========================
    const std::vector<const char*> input_node_names_S2{
        "/dense_motion_network/GridSample_output_0",
        "/dense_motion_network/Sub_3_output_0",
        "/dense_motion_network/Concat_1_output_0"
    };
    const std::vector<size_t> GridSample_S2_dims{22,4,16,64,64};
    const std::vector<size_t> Sub_3_dims = {1,21,16,64,64};
    const std::vector<size_t> Concat_1_dims = {1,22,16,64,64,3};

    for (int i = 0; i < model_S2->inputs().size(); i++)
    {
        assert(model_S2->input(i).get_any_name().c_str() == input_node_names_S2[i]);
    }
    
    InferMath::Tensor3D GridSample_input_S2(22,4,16,64,64);
    GridSample_input_S2.setData(infer_request_S1->get_output_tensor(0).data<float>(),22*4*16*64*64);
    InferMath::Grid3D GridSample_grid_S2(22,16,64,64);
    GridSample_grid_S2.setData(infer_request_S1->get_output_tensor(1).data<float>(),22*16*64*64*3);
    start = std::chrono::steady_clock::now();
    InferMath::Tensor3D GridSample_output_S2 = InferMath::mathGridsample3D(GridSample_input_S2,GridSample_grid_S2,false);
    end = std::chrono::steady_clock::now();
    double cost_time_1 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_1;
    min_cost_times[1] = std::min(min_cost_times[1],cost_time_1);
    max_cost_times[1] = std::max(max_cost_times[1],cost_time_1);
    sum_cost_times[1] += cost_time_1 ;
    ov::Tensor GridSample_S2_tensor(ov::element::f32, ov::Shape(GridSample_S2_dims), GridSample_output_S2.ptr());
    ov::Tensor Sub_3_tensor(ov::element::f32, ov::Shape(Sub_3_dims), infer_request_S1->get_output_tensor(2).data<float>());
    ov::Tensor Concat_1_tensor(ov::element::f32, ov::Shape(Concat_1_dims), infer_request_S1->get_output_tensor(3).data<float>());
    infer_request_S2->set_input_tensor(0,GridSample_S2_tensor);
    infer_request_S2->set_input_tensor(1,Sub_3_tensor);
    infer_request_S2->set_input_tensor(2,Concat_1_tensor);
    //========================== 推理 ==========================
    start = std::chrono::steady_clock::now();
    infer_request_S2->infer();
    end = std::chrono::steady_clock::now();
    double cost_time_2 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_2;
    min_cost_times[2] = std::min(min_cost_times[2],cost_time_2);
    max_cost_times[2] = std::max(max_cost_times[2],cost_time_2);
    sum_cost_times[2] += cost_time_2 ;
//================================= Step3 =========================================
    auto model_S3 = m_core->read_model(m_model_name_S3);

    assert(model_S3->inputs().size() == 2);
    assert(model_S3->outputs().size() == 1);

    auto compiled_model_S3 = std::make_unique<ov::CompiledModel>(m_core->compile_model(model_S3, m_device));
    auto infer_request_S3 = std::make_unique<ov::InferRequest>(compiled_model_S3->create_infer_request());

    //========================== 输入 ==========================
    const std::vector<const char*> input_node_names_S3{
        "/dense_motion_network/hourglass/decoder/Relu_output_0",
        "/GridSample_output_0"
    };
    const std::vector<size_t> Relu_dims = {1,142,16,64,64};
    const std::vector<size_t> GridSample_S3_dims{1,32,16,64,64};

    for (int i = 0; i < model_S3->inputs().size(); i++)
    {
        assert(model_S3->input(i).get_any_name().c_str() == input_node_names_S3[i]);
    }
    
    InferMath::Tensor3D GridSample_input_S3(1,32,16,64,64);
    GridSample_input_S3.setData(input_datas[0],1*32*16*64*64);
    InferMath::Grid3D GridSample_grid_S3(1,16,64,64);
    GridSample_grid_S3.setData(infer_request_S2->get_output_tensor(1).data<float>(),1*16*64*64*3);
    start = std::chrono::steady_clock::now();
    InferMath::Tensor3D GridSample_output_S3 = InferMath::mathGridsample3D(GridSample_input_S3,GridSample_grid_S3,false);
    end = std::chrono::steady_clock::now();
    double cost_time_3 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_3;
    min_cost_times[3] = std::min(min_cost_times[3],cost_time_3);
    max_cost_times[3] = std::max(max_cost_times[3],cost_time_3);
    sum_cost_times[3] += cost_time_3;
    ov::Tensor Relu_tensor(ov::element::f32, ov::Shape(Relu_dims), infer_request_S2->get_output_tensor(0).data<float>());
    ov::Tensor GridSample_S3_tensor(ov::element::f32, ov::Shape(GridSample_S3_dims), GridSample_output_S3.ptr());
    

    infer_request_S3->set_input_tensor(0,Relu_tensor);
    infer_request_S3->set_input_tensor(1,GridSample_S3_tensor);
    //========================== 推理 ==========================
    start = std::chrono::steady_clock::now();
    infer_request_S3->infer();
    end = std::chrono::steady_clock::now();
    double cost_time_4 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    cost_time_0 += cost_time_4;
    min_cost_times[4] = std::min(min_cost_times[4],cost_time_4);
    max_cost_times[4] = std::max(max_cost_times[4],cost_time_4);
    sum_cost_times[4] += cost_time_4;
    std::cout << "Task: 5_openvino Run Over ...... " << std::endl;

    for (size_t i = 0; i < 5; i++)
    {
        std::cout << "===================== State:" << i << " =======================" << std::endl;
        std::cout << "Min:" << min_cost_times[i] << std::endl;
        std::cout << "Max:" << max_cost_times[i] << std::endl;
        std::cout << "Avg:" << sum_cost_times[i] / epoch << std::endl;
    }
    
    
    errno_t code = memcpy_s(output_data,1*512*512*3*sizeof(float),infer_request_S3->get_output_tensor(0).data<float>(),1*512*512*3*sizeof(float));
    for (size_t i = 990; i < 1000; i++)
    {
        std::cout << *(output_data+i) << (i==999 ? "" : " | ");
    }
    std::cout << std::endl;
    return cost_time_0;
}

double MyProcess::process_2(const std::vector<float*> &input_datas,float* output_data){
//================================= Step1 =========================================

    auto MyGridSample_extension = ov::frontend::OpExtension<TemplateExtension::AddGridSamplePlugin>("MyGridSample");
    m_core->add_extension(MyGridSample_extension);
    auto model_S1 = m_core->read_model(m_model_name_S1);

    assert(model_S1->inputs().size() == 3);
    assert(model_S1->outputs().size() == 1);

    auto compiled_model_S1 = std::make_unique<ov::CompiledModel>(m_core->compile_model(model_S1, m_device));
    auto infer_request_S1 = std::make_unique<ov::InferRequest>(compiled_model_S1->create_infer_request());
    //========================== 输入 ==========================
    const std::vector<const char*> input_node_names_S1{
        "feature_3d",
        "kp_driving",
        "kp_source"
    };
    const std::vector<size_t> feature_3d_dims{1,32,16,64,64};
    const std::vector<size_t> kp_driving_dims{1,21,3};
    const std::vector<size_t> kp_source_dims{1,21,3};
    for (int i = 0; i < model_S1->inputs().size(); i++)
    {
        assert(model_S1->input(i).get_any_name().c_str() == input_node_names_S1[i]);
    }
    ov::Tensor feature_3d_tensor(ov::element::f32, ov::Shape(feature_3d_dims), input_datas[0]);
    ov::Tensor kp_driving_tensor(ov::element::f32, ov::Shape(kp_driving_dims), input_datas[1]);
    ov::Tensor kp_source_tensor(ov::element::f32, ov::Shape(kp_source_dims), input_datas[2]);
    infer_request_S1->set_input_tensor(0,feature_3d_tensor);
    infer_request_S1->set_input_tensor(1,kp_driving_tensor);
    infer_request_S1->set_input_tensor(2,kp_source_tensor);

    //========================== 推理 ==========================
    auto start = std::chrono::steady_clock::now();
    infer_request_S1->infer();
    auto end = std::chrono::steady_clock::now();
    double cost_time_0 = std::round(std::chrono::duration<double,std::milli>(end-start).count());
//================================= Step2 =========================================

    infer_request_S1->get_output_tensor(0).data<float>();
    std::cout << "Task: 5_openvino Run Over ...... " << std::endl;
    
    errno_t code = memcpy_s(output_data,1*512*512*3*sizeof(float),infer_request_S1->get_output_tensor(0).data<float>(),1*512*512*3*sizeof(float));
    for (size_t i = 990; i < 1000; i++)
    {
        std::cout << *(output_data+i) << (i==999 ? "" : " | ");
    }
    std::cout << std::endl;
    return cost_time_0;
}


MyProcess::~MyProcess(){
    delete min_cost_times;
    delete max_cost_times;
    delete sum_cost_times;
}