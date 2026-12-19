import torch
import torch.nn as nn
import torch.onnx
import torch.nn.functional as F
import os
import warnings

class FinalSupportedModel(nn.Module):
    def __init__(self):
        super(FinalSupportedModel, self).__init__()

        self.conv1 = nn.Conv2d(4, 8, 3, padding=1)

        self.bn = nn.BatchNorm2d(8)
        self.in_norm = nn.InstanceNorm2d(8, track_running_stats=True)
        self.ln = nn.LayerNorm([8, 32, 32])

        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU(0.1)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)
        self.elu = nn.ELU()
        self.selu = nn.SELU()
        self.softplus = nn.Softplus()
        self.gelu = nn.GELU()

        self.maxpool = nn.MaxPool2d(2)
        self.avgpool = nn.AvgPool2d(2)
        self.global_avg = nn.AdaptiveAvgPool2d((1, 1))

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(512, 128)

        self.register_buffer('dummy_idx', torch.tensor([0], dtype=torch.int64))

    def forward(self, x):
        results = []

        x1 = self.conv1(x)
        x1 = self.bn(x1)
        x1 = self.relu(x1)

        x2 = self.conv1(x)
        x2 = self.in_norm(x2)
        x2 = self.leaky_relu(x2)

        x3 = self.conv1(x)
        x3 = self.ln(x3)
        x3 = self.tanh(x3)

        x4 = self.conv1(x)
        x4 = self.sigmoid(x4)

        out = x1 + x2 + x3 + x4

        out_max = self.maxpool(out)
        out_avg = self.avgpool(out_max)

        flat = self.flatten(out_avg)
        fc_out = self.fc(flat)
        results.append(fc_out.sum().view(1))

        reshaped = fc_out.view(1, 8, 16)
        transposed = reshaped.transpose(1, 2)
        results.append(transposed.sum().view(1))

        y = x * 0.5
        results.append(torch.add(x, y).sum().view(1))
        results.append(torch.sub(x, y).sum().view(1))
        results.append(torch.mul(x, y).sum().view(1))
        results.append(torch.div(x, y + 1.0).sum().view(1))

        results.append(torch.abs(x).sum().view(1))
        results.append(torch.pow(torch.abs(x), 2).sum().view(1))
        results.append(torch.sin(x).sum().view(1))
        results.append(torch.clamp(x, -0.5, 0.5).sum().view(1))

        cat_res = torch.cat([x, x], dim=1)
        split_res = torch.chunk(cat_res, 2, dim=1)
        results.append(split_res[0].sum().view(1))

        expand_res = x[:, 0:1, :, :].expand(1, 4, 32, 32)
        results.append(expand_res.sum().view(1))

        results.append(self.global_avg(x).sum().view(1))

        final_out = torch.cat(results, dim=0).sum()
        return final_out

def export_model():
    model = FinalSupportedModel()
    model.eval()
    dummy_input = torch.randn(1, 4, 32, 32)
    output_dir = "./onnx_model"
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    output_path = os.path.join(output_dir, "model.onnx")

    print(f"🚀 正在导出最终模型 (移除 GroupNorm) 到: {output_path}")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="You are using the legacy TorchScript-based ONNX export.*",
            category=DeprecationWarning,
        )
        torch.onnx.export(
            model, dummy_input, output_path,
            opset_version=17,
            input_names=['input'], output_names=['output'],
            do_constant_folding=False,
            dynamo=False,
        )
    print("✅ 导出成功！")

if __name__ == "__main__":
    export_model()
