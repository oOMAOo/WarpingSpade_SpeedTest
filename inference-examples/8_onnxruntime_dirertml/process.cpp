#include "process.hpp"
#include <Windows.h>

#include <cassert>
#include <numeric>
#include <iostream>
#include <filesystem>
#include "onnxruntime_cxx_api.h"
#include "core/providers/dml/dml_provider_factory.h"
#include "DirectML.h"
// DX12 Headers
#include "d3dx12.h"
#include <DirectXMath.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl.h>


inline void ThrowOnFail(HRESULT hr) {
  if (FAILED(hr)) {
    throw std::exception();
  }
}

MyProcess::MyProcess(const std::string& model):m_model_name(model)
{
}

// From https://github.com/NVIDIA/ProViz-AI-Samples/blob/dml/onnxruntime_cpp_samples/dml_provider/src/OrtDXUtils.cpp
Microsoft::WRL::ComPtr<IDXGIAdapter4> GetDXGIAdapter(bool useWarp) {
    // IDXGIFactory 1 2 3 4 代表不同版本
    Microsoft::WRL::ComPtr<IDXGIFactory4> dxgiFactory;
    UINT createFactoryFlags = 0;
    ThrowOnFail(CreateDXGIFactory2(createFactoryFlags, IID_PPV_ARGS(&dxgiFactory)));

    Microsoft::WRL::ComPtr<IDXGIAdapter1> dxgiAdapter1;
    Microsoft::WRL::ComPtr<IDXGIAdapter4> dxgiAdapter4;

    if (useWarp) {
        ThrowOnFail(dxgiFactory->EnumWarpAdapter(IID_PPV_ARGS(&dxgiAdapter1)));
        ThrowOnFail(dxgiAdapter1.As(&dxgiAdapter4));
    } else {
    size_t maxDedicatedVideoMemory = 0;

    for (UINT i = 0;
          dxgiFactory->EnumAdapters1(i, &dxgiAdapter1) != DXGI_ERROR_NOT_FOUND;
          ++i) {
        DXGI_ADAPTER_DESC1 adapterDesc1;
        dxgiAdapter1->GetDesc1(&adapterDesc1);
        if ((adapterDesc1.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
                SUCCEEDED(D3D12CreateDevice(dxgiAdapter1.Get(),  D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), nullptr)) &&
                adapterDesc1.DedicatedVideoMemory > maxDedicatedVideoMemory) {
                maxDedicatedVideoMemory = adapterDesc1.DedicatedVideoMemory;
            ThrowOnFail(dxgiAdapter1.As(&dxgiAdapter4));
      }
    }
  }

  return dxgiAdapter4;
}
// From https://github.com/NVIDIA/ProViz-AI-Samples/blob/dml/onnxruntime_cpp_samples/dml_provider/src/OrtDXUtils.cpp
Microsoft::WRL::ComPtr<ID3D12Device2> CreateDXDevice(Microsoft::WRL::ComPtr<IDXGIAdapter4> inAdapter) {
    Microsoft::WRL::ComPtr<ID3D12Device2> d3d12Device2;
    ThrowOnFail(D3D12CreateDevice(inAdapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                  IID_PPV_ARGS(&d3d12Device2)));
    return d3d12Device2;
}


//2156ms
double MyProcess::process(const std::vector<float*> &input_datas,float* output_data){

    auto env = std::make_unique<Ort::Env>(OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,"onnxruntime_infer");
    auto session_options = std::make_unique<Ort::SessionOptions>();

    Microsoft::WRL::ComPtr<IDXGIAdapter4> my_adapter = GetDXGIAdapter(false);
    Microsoft::WRL::ComPtr<ID3D12Device2> my_device = CreateDXDevice(my_adapter);

    Microsoft::WRL::ComPtr<ID3D12CommandQueue> my_queue;
          //命令队列信息配置
    D3D12_COMMAND_QUEUE_DESC cq_desc = {};
    cq_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT; // 命令列表类型：DIRECT/COMPUTE/COPY
    cq_desc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL; // 执行优先级
    cq_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    cq_desc.NodeMask = 0;  // 多GPU适配器掩码（0表示单GPU）
    //创建命令队列（用于提交命令列表给GPU执行）
    ThrowOnFail(my_device->CreateCommandQueue(&cq_desc, IID_PPV_ARGS(&my_queue)));

    DML_CREATE_DEVICE_FLAGS dml_device_flags = DML_CREATE_DEVICE_FLAG_NONE;
    // 创建DML驱动
    Microsoft::WRL::ComPtr<IDMLDevice> my_dml_device;
    ThrowOnFail(DMLCreateDevice(my_device.Get(), dml_device_flags,
                              IID_PPV_ARGS(&my_dml_device)));

    OrtStatus* ort_status = OrtSessionOptionsAppendExecutionProviderEx_DML(*session_options, my_dml_device.Get(),my_queue.Get());
    if (ort_status) {
      const char* error_msg = Ort::GetApi().GetErrorMessage(ort_status);
    std::cerr << "Add DML Provider in error: " << error_msg << std::endl;
                Ort::GetApi().ReleaseStatus(ort_status);
                return false;
    }

    session_options->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    std::wstring w_model_path = std::filesystem::path(std::u8string(m_model_name.begin(),m_model_name.end())).wstring();
    const ORTCHAR_T* model_path = w_model_path.c_str(); 
    auto session = std::make_unique<Ort::Session>(*(env.get()), model_path, *(session_options.get()));
    assert(session);

    auto mem_info = std::make_unique<Ort::MemoryInfo>(
            Ort::MemoryInfo::CreateCpu(
                OrtAllocatorType::OrtArenaAllocator, 
                OrtMemType::OrtMemTypeDefault
            )
        );
    assert(!mem_info);

    assert(session->GetInputCount() == 3);
    assert(session->GetOutputCount() == 1);

    //========================== 输入 ==========================
    assert(input_datas.size() == 3);//必须有3组数据
    std::vector<Ort::Value> input_tensors;
    std::vector<int64_t> feature_3d_dims{1,32,16,64,64};
    std::vector<int64_t> kp_driving_dims{1,21,3};
    std::vector<int64_t> kp_source_dims{1,21,3};
    int feature_3d_size = std::accumulate(feature_3d_dims.begin(), feature_3d_dims.end(), 1, std::multiplies<size_t>());
    int kp_driving_size = std::accumulate(kp_driving_dims.begin(), kp_driving_dims.end(), 1, std::multiplies<size_t>());
    int kp_source_size = std::accumulate(kp_source_dims.begin(), kp_source_dims.end(), 1, std::multiplies<size_t>());

    // feature_3d
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[0], feature_3d_size,
                feature_3d_dims.data(), feature_3d_dims.size()));
    // kp_driving
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[1], kp_driving_size,
                kp_driving_dims.data(), kp_driving_dims.size()));
    // kp_source
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, input_datas[2], kp_source_size,
                kp_source_dims.data(), kp_source_dims.size()));

    //========================== 输出 ==========================
    std::vector<int64_t> out_dims{1,3,512,512};
    int out_dims_size = std::accumulate(out_dims.begin(), out_dims.end(), 1, std::multiplies<size_t>());
    std::vector<Ort::Value> output_tensors;
    output_tensors.push_back(Ort::Value::CreateTensor<float>(
                *mem_info, output_data, out_dims_size,
                out_dims.data(), out_dims.size())
            );
    //========================== 推理 ==========================
        
    std::vector<const char*> input_node_names{"feature_3d","kp_driving","kp_source"};
    std::vector<const char*> output_node_names{"out"};
    auto start = std::chrono::steady_clock::now();
    session->Run(Ort::RunOptions{nullptr}, 
        input_node_names.data(),
        input_tensors.data(), 
        input_tensors.size(), 
        output_node_names.data(),
        output_tensors.data(),
        output_tensors.size());
    auto end = std::chrono::steady_clock::now();
    std::cout << "Task: 8_onnxruntime_dirertml Run Over ......" << std::endl;
    double cost_time = std::round(std::chrono::duration<double,std::milli>(end-start).count());
    for (size_t i = 990; i < 1000; i++)
    {
        std::cout << *(output_data+i) << (i==999 ? "" : " | ");
    }
    std::cout << std::endl;
    return cost_time;
}