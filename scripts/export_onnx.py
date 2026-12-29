"""Export FaceNet (VGGFace2) to ONNX with float16 weights that are cast back to float32 at load.

Halves the download (about 46 MB instead of 92 MB) while every calculation still runs in float32.
"""
import numpy as np, onnx, torch
from onnx import helper, numpy_helper, TensorProto
from facenet_pytorch import InceptionResnetV1

m = InceptionResnetV1(pretrained="vggface2").eval()
x = torch.randn(1, 3, 160, 160)
torch.onnx.export(m, x, "facenet_fp32.onnx", input_names=["input"], output_names=["embedding"],
                  dynamic_axes={"input": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
g = onnx.load("facenet_fp32.onnx")
graph = g.graph
new_inits, casts = [], []
for init in list(graph.initializer):
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.size >= 1024:
        h = init.name + "_fp16"
        new_inits.append(numpy_helper.from_array(arr.astype(np.float16), h))
        casts.append(helper.make_node("Cast", [h], [init.name], to=TensorProto.FLOAT, name=init.name + "_cast"))
        graph.initializer.remove(init)
graph.initializer.extend(new_inits)
nodes = list(graph.node)
del graph.node[:]
graph.node.extend(casts + nodes)
onnx.checker.check_model(g)
onnx.save(g, "facenet.onnx")
print("saved")
