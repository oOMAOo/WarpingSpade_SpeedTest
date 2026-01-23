#include "process.hpp"

#include <cassert>
#include <numeric>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <cuda_runtime_api.h>
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
// #include "addgridsampleplugin.hpp"
class MyLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
};
bool convertONNXToTensorRT(
    const std::string& onnx_path, const std::string& trt_engine_name, bool fp16_flag) {
    MyLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    assert(builder,"Convert ONNX to TensorRT : Create builder in error..." );

    // nvinfer1::plugin::AddGridSamplePluginCreator* addGridSampleCreator = new nvinfer1::plugin::AddGridSamplePluginCreator();
    // auto* pluginRegistry = getPluginRegistry();
    // pluginRegistry->registerCreator(*addGridSampleCreator, "MyGridSample");
    const auto explicit_batch = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(explicit_batch));
    assert(network,"Convert ONNX to TensorRT : Create network in error...");

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    assert(parser,"Convert ONNX to TensorRT : Create onnx parser in error...");
    if (!parser->parseFromFile(std::filesystem::path(std::u8string(onnx_path.begin(),onnx_path.end())).string().c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "Convert ONNX to TensorRT : Can't parser the ONNX file" << onnx_path << std::endl;
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            std::cerr << "    " << parser->getError(i)->desc() << std::endl;
        }
        return false;
    }

    // 创建构建配置
    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());

    assert(config,"Convert ONNX to TensorRT : Create builder config in error...");
    if (fp16_flag && builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
        std::cout << "    Set FP16 model..." << std::endl;
    }
    else if (fp16_flag) {
        std::cout << "   Your GPU don't support FP16 model..." << std::endl;
    }
    assert(network->getNbInputs() == 3,"network NbInputs!=shapes.size()");

    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
    assert(profile,"Convert ONNX to TensorRT : Create profile in error...");

    // 构建引擎
    std::unique_ptr<nvinfer1::IHostMemory> serialized_model(builder->buildSerializedNetwork(*network, *config));
    assert(serialized_model,"Can't serialized the Network.");

    // 保存引擎文件
    std::filesystem::path curr_path = std::filesystem::current_path();
    std::ofstream engine_file(curr_path.string() + "\\" + trt_engine_name, std::ios::binary);
    assert(engine_file.is_open(),std::string("can't create trt file: ") + trt_engine_name);
    std::cout << "    Save model path: " << trt_engine_name << std::endl;
    engine_file.write(static_cast<const char*>(serialized_model->data()), serialized_model->size());
    engine_file.close();
    return true;
}


// 加载模型文件
std::vector<unsigned char> loadEngineFile(const std::string& file_name)
{
    std::vector<unsigned char> engine_data;
    std::ifstream engine_file(file_name, std::ios::binary);
    assert(engine_file.is_open() && "Unable to load engine file.");
    engine_file.seekg(0, engine_file.end);
    int length = engine_file.tellg();
    engine_data.resize(length);
    engine_file.seekg(0, engine_file.beg);
    engine_file.read(reinterpret_cast<char*>(engine_data.data()), length);
    return engine_data;
}

void deserializeEngine(std::string& engine_name, nvinfer1::IRuntime** runtime, nvinfer1::ICudaEngine** engine, nvinfer1::IExecutionContext** context) {
    std::ifstream file(engine_name, std::ios::binary);
    if (!file.good()) {
        std::cerr << "read " << engine_name << " error!" << std::endl;
        assert(false);
    }
    auto plan = loadEngineFile(engine_name);
    MyLogger logger;
    *runtime = nvinfer1::createInferRuntime(logger);
    assert(*runtime);
    *engine = (*runtime)->deserializeCudaEngine(plan.data(), plan.size());
    assert(*engine);
    *context = (*engine)->createExecutionContext();
    assert(*context);
    plan.clear();
}

MyProcess::MyProcess(const std::string& model):m_model_name(model)
{
}

double MyProcess::process(const std::vector<float*> &input_datas,float* output_data){
    std::string plugin_model = "warping_spade.trt";
    if(!std::filesystem::exists(plugin_model)){
        if(!convertONNXToTensorRT(m_model_name,plugin_model,false)){
            assert(false,"convertONNXToTensorRT Error!");   
        }
    }
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    //反序列化引擎文件
    deserializeEngine(plugin_model, &runtime, &engine, &context);
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // 输入数据
    constexpr int model_1_input1_size = 1*32*16*64*64;
    constexpr int model_1_input2_size = 1*21*3;
    constexpr int model_1_input3_size = 1*21*3;

    //准备 GPU 输入输出 Buffer
    float* input_gpu_buffers[3];
    float* output_gpu_buffer[1];

    //输入 GPU显存
    cudaMalloc((void**)&input_gpu_buffers[0], model_1_input1_size * sizeof(float));
    cudaMalloc((void**)&input_gpu_buffers[1], model_1_input2_size * sizeof(float));
    cudaMalloc((void**)&input_gpu_buffers[2], model_1_input3_size * sizeof(float));
    cudaMemcpyAsync(input_gpu_buffers[0], input_datas[0], model_1_input1_size * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(input_gpu_buffers[1], input_datas[1], model_1_input2_size * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(input_gpu_buffers[2], input_datas[2], model_1_input3_size * sizeof(float), cudaMemcpyHostToDevice, stream);
    context->setInputTensorAddress("feature_3d", input_gpu_buffers[0]);
    context->setInputTensorAddress("kp_driving", input_gpu_buffers[1]);
    context->setInputTensorAddress("kp_source", input_gpu_buffers[2]);

    //输出 GPU显存
    cudaMalloc((void**)&output_gpu_buffer[0], 1*3*512*512 * sizeof(float));
    context->setOutputTensorAddress("out", output_gpu_buffer[0]);
    auto start = std::chrono::steady_clock::now();
    if (!context->enqueueV3(stream)) {
        std::cerr << "Error: Inference run failed!" << std::endl;
        return -1;
    }
    auto end = std::chrono::steady_clock::now();
    double cost_time = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    //Copy输出
    cudaMemcpyAsync(output_data, output_gpu_buffer[0], 1*3*512*512 * sizeof(float), cudaMemcpyDeviceToHost,stream);
    cudaStreamSynchronize(stream);
    cudaFree(input_gpu_buffers[0]);
    cudaFree(input_gpu_buffers[1]);
    cudaFree(input_gpu_buffers[2]);
    cudaFree(output_gpu_buffer[0]);
    delete context;
    delete engine;
    delete runtime;
    //========================== 推理 ==========================
    for (size_t i = 990; i < 1000; i++)
    {
        std::cout << *(output_data+i) << (i==999 ? "" : " | ");
    }
    std::cout << std::endl;
    return cost_time;
}