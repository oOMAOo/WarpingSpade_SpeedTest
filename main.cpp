#include <filesystem>
#include <string>
#include <iostream>
#include <fstream>
#include <map>
#include <opencv2/opencv.hpp>
using namespace std;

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

double cosineSimilarity(cv::Mat& feature1, cv::Mat& feature2) {
    CV_Assert(feature1.rows == 1 && feature2.rows == 1 && feature1.cols == feature2.cols);
    double dot = feature1.dot(feature2);
    double norm1 = cv::norm(feature1);
    double norm2 = cv::norm(feature2);
    return dot / (norm1 * norm2);
}

int main(){
    string out_path = ("D:\\workplace\\WarpingSpade_SpeedTest\\outputs");

    std::map<std::string,std::vector<float>> datas;
    for (auto file : filesystem::directory_iterator(out_path))
    {
        std::cout << file.path() << std::endl;
        datas[file.path().filename().string()] = readDataFromFile(file.path().string().c_str());
    }

    for (auto e_data : datas)
    {
        cv::Mat current_mat(1,e_data.second.size(),CV_32F,e_data.second.data());
        for (auto diff_data : datas)
        {
            if(diff_data.first != e_data.first){
                cv::Mat diff_mat(1,diff_data.second.size(),CV_32F,diff_data.second.data());
                std::cout << diff_data.first << " VS " << e_data.first << " : " << cosineSimilarity(diff_mat,current_mat) << std::endl;
            }
        }
        
    }
    
    
    
    
    
}