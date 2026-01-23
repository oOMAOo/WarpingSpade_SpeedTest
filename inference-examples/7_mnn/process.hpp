#pragma once
#include <string>
#include <vector>
#include <MNN/Interpreter.hpp>
#include <MNN/AutoTime.hpp>
//避免与process库重名
class MyProcess
{
public:
    MyProcess(const std::string& model);
    double process(const std::vector<float*> &input_datas,float* output_data);
    ~MyProcess();
private:
    std::string m_model_name;
    std::shared_ptr<MNN::Interpreter> m_mnnNet;
    MNN::Tensor* m_feature_3d_input;
    MNN::Tensor* m_kp_driving_input;
    MNN::Tensor* m_kp_source_input;
    MNN::Session* m_session;
};

