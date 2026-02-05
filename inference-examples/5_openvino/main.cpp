#include "process.hpp"
#include <iostream>
#include <string>
#include <vector>
#include <format>
#include <cassert>
#include <fstream>
inline std::vector<float> readDataFromFile(const char* file_path){
    std::ifstream file(file_path);
    if(!file.is_open()){
        std::cout << file_path << " Open in Error!" << std::endl;
        return std::vector<float>();
    }
    std::vector<float> data;
    std::string line;
    while (std::getline(file,line))
    {
        data.push_back(static_cast<float>(atof(line.c_str())));
    }
    file.close();
    return std::move(data);
}
int main(int argc, const char *const argv[]){
    std::cout << argc << std::endl;

    if (argc != 3)
    {
        std::cerr << "run *.exe *[path of input(feature_3d.txt kp_driving.txt kp_source.txt)] *.txt[path of output]" << std::endl;
        return -1;
    }
    std::string input_path(argv[1]);
    std::string output_file(argv[2]);
     

    std::string model_name_S1 = "D:\\workplace\\WarpingSpade_SpeedTest\\models\\warping_spade1.onnx";
    std::string model_name_S2 = "D:\\workplace\\WarpingSpade_SpeedTest\\models\\warping_spade1.onnx";
    std::string model_name_S3 = "D:\\workplace\\WarpingSpade_SpeedTest\\models\\warping_spade1.onnx";
    
    MyProcess process(model_name_S1,model_name_S2,model_name_S3);
    auto feature_3d_input = readDataFromFile((input_path+"/feature_3d.txt").c_str());
    auto kp_driving_input = readDataFromFile((input_path+"/kp_driving.txt").c_str());
    auto kp_source_input = readDataFromFile((input_path+"/kp_source.txt").c_str());
    constexpr int feature_3d_size = 1*32*16*64*64;
    constexpr int kp_driving_size = 1*21*3;
    constexpr int kp_source_size = 1*21*3;
    if (feature_3d_input.size() != feature_3d_size || kp_driving_input.size() != kp_driving_size || kp_source_input.size() != kp_source_size)
    {
        std::cerr << "feature_3d / kp_driving / kp_source size is not true" << std::endl;
        return -1;
    }
    
    auto out = new float[1*3*512*512]{0};

    double min_time = std::numeric_limits<double>::max();
    double max_time = 0.0;
    double avg_time = std::numeric_limits<double>::max();
    double sum_time = 0.0;
    for (size_t i = 0; i < 200; i++)
    {
        double cost_time = process.process_2({feature_3d_input.data(),kp_driving_input.data(),kp_source_input.data()},out);
        min_time = std::min(min_time,cost_time);
        max_time = std::max(max_time,cost_time);
        sum_time += cost_time;
        avg_time = sum_time/(i+1);
    }
    std::cout << std::format("Infer5 Infer ================= min[{}]ms  max[{}]ms  avg[{}]ms ===============",min_time,max_time,avg_time);

    std::ofstream out_file(output_file);
    if(out_file.is_open()){
        for (size_t i = 0; i < 1*3*512*512; i++)
        {
            out_file << std::to_string(*(out+i)) << (i == 1*3*512*512-1 ? "" : "\n");
        }
        
    }else{
        std::cerr << output_file << " opened failed!" << std::endl;
    }


    delete[] out;
}
