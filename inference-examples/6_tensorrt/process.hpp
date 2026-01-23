#pragma once
#include <string>
#include <vector>
#include <memory>
//避免与process库重名
class MyProcess
{
public:
    MyProcess(const std::string& model);
    double process(const std::vector<float*> &input_datas,float* output_data);
    ~MyProcess() = default;
private:
    std::string m_model_name;
};

