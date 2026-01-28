#pragma once
#include <string>
#include <vector>
#include <memory>
#include "openvino/openvino.hpp"
//避免与process库重名
class MyProcess
{
public:
    MyProcess(const std::string& model_S1,const std::string& model_S2,const std::string& model_S3);
    double process(const std::vector<float*> &input_datas,float* output_data);
    ~MyProcess() = default;
private:
    int epoch;
    double min_cost_times[5]{std::numeric_limits<double>::max()};
    double max_cost_times[5]{0};
    double sum_cost_times[5]{0};
    std::unique_ptr<ov::Core> m_core;
    std::string m_device;
    std::string m_model_name_S1;
    std::string m_model_name_S2;
    std::string m_model_name_S3;
};

