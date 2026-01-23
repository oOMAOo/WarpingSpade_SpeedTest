#include "process.hpp"

#include <cassert>
#include <chrono>
#include <iostream>

MyProcess::MyProcess(const std::string& model):m_model_name(model)
{
    std::cout << m_model_name << std::endl;
    m_mnnNet = std::shared_ptr<MNN::Interpreter>(MNN::Interpreter::createFromFile(m_model_name.c_str()));
    MNN::ScheduleConfig netConfig;
    netConfig.type = MNN_FORWARD_CPU;
    m_session = m_mnnNet->createSession(netConfig);
    assert(m_session);
    m_feature_3d_input = m_mnnNet->getSessionInput(m_session, "feature_3d");
    assert(m_feature_3d_input);
    m_kp_driving_input = m_mnnNet->getSessionInput(m_session, "kp_driving");
    assert(m_kp_driving_input);
    m_kp_source_input = m_mnnNet->getSessionInput(m_session, "kp_source");
    assert(m_kp_source_input);
}

double MyProcess::process(const std::vector<float*> &input_datas,float* output_data){

    // 输入数据
    constexpr int model_1_input1_size = 1*32*16*64*64;
    constexpr int model_1_input2_size = 1*21*3;
    constexpr int model_1_input3_size = 1*21*3;
    // 输入节点指针
    void* feature_3d_host = m_feature_3d_input->map(MNN::Tensor::MAP_TENSOR_WRITE, m_feature_3d_input->getDimensionType());
    void* kp_driving_host = m_kp_driving_input->map(MNN::Tensor::MAP_TENSOR_WRITE, m_kp_driving_input->getDimensionType());
    void* kp_source_host = m_kp_source_input->map(MNN::Tensor::MAP_TENSOR_WRITE, m_kp_source_input->getDimensionType());
    memcpy(feature_3d_host, input_datas[0], model_1_input1_size*sizeof(float));
    memcpy(kp_driving_host, input_datas[1], model_1_input2_size*sizeof(float));
    memcpy(kp_source_host, input_datas[2], model_1_input3_size*sizeof(float));
    m_feature_3d_input->unmap(MNN::Tensor::MAP_TENSOR_WRITE, m_feature_3d_input->getDimensionType(), feature_3d_host);
    m_kp_driving_input->unmap(MNN::Tensor::MAP_TENSOR_WRITE, m_kp_driving_input->getDimensionType(), kp_driving_host);
    m_kp_source_input->unmap(MNN::Tensor::MAP_TENSOR_WRITE, m_kp_source_input->getDimensionType(), kp_source_host);

    auto start = std::chrono::steady_clock::now();
    m_mnnNet->runSession(m_session);
    auto output = m_mnnNet->getSessionOutput(m_session, "out");
    auto end = std::chrono::steady_clock::now();
    std::cout << "Task: 7_mnn Run Over ......" << output->size() <<  std::endl;
    double cost_time = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    float* out_data = (float*)output->map(MNN::Tensor::MAP_TENSOR_READ, output->getDimensionType());
    memcpy(output_data, out_data, 1*3*512*512*sizeof(float));
    for (size_t i = 990; i < 1000; i++)
    {
        std::cout << *(output_data+i) << (i==999 ? "" : " | ");
    }
    std::cout << std::endl;
    return cost_time;
}

MyProcess::~MyProcess()
{
    if(m_session) 
        m_mnnNet->releaseSession(m_session);
}