#pragma once
#include <string>
#include <vector>
//避免与process库重名
class MyProcess
{
public:
    MyProcess(const std::string& model_S1,const std::string& model_S2,const std::string& model_S3);
    double process(const std::vector<float*> &input_datas,float* output_data);
    ~MyProcess();
private:
    int epoch;
    double min_cost_times[5];
    double max_cost_times[5];
    double sum_cost_times[5];
    std::string m_model_name_S1;
    std::string m_model_name_S2;
    std::string m_model_name_S3;
};

