"""Read the public tensor descriptors of a Kirin DDK external-weight OMC."""

import struct

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def _model_schema():
    # Subset of Ascend metadef's ge_ir.proto. Protobuf skips the other fields.
    field = descriptor_pb2.FieldDescriptorProto
    schema = descriptor_pb2.FileDescriptorProto(name="kirin_omc_ports.proto", syntax="proto3")
    for name, members in (
        ("Shape", ((1, "dim", field.TYPE_INT64, True),)),
        ("Tensor", ((1, "name", field.TYPE_STRING, False), (2, "dtype", field.TYPE_INT32, False),
                    (3, "shape", "Shape", False))),
        ("Op", ((1, "name", field.TYPE_STRING, False), (2, "type", field.TYPE_STRING, False),
                (23, "input_name", field.TYPE_STRING, True), (24, "src_name", field.TYPE_STRING, True),
                (33, "input_desc", "Tensor", True), (34, "output_desc", "Tensor", True))),
        ("Graph", ((4, "input", field.TYPE_STRING, True), (5, "output", field.TYPE_STRING, True),
                   (6, "op", "Op", True))),
        ("Model", ((7, "graph", "Graph", True),)),
    ):
        message = schema.message_type.add(name=name)
        for number, field_name, kind, repeated in members:
            member = message.field.add(name=field_name, number=number,
                                       label=field.LABEL_REPEATED if repeated else field.LABEL_OPTIONAL)
            if isinstance(kind, str):
                member.type = field.TYPE_MESSAGE
                member.type_name = "." + kind
            else:
                member.type = kind
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Model"))


_Model = _model_schema()
_F32 = 1


def _main_graph(path):
    with path.open("rb") as stream:
        header = stream.read(256)
        if len(header) != 256 or header[:4] != b"IMOD":
            raise ValueError(f"{path}: unsupported OMC header")
        count_bytes = stream.read(4)
        if len(count_bytes) != 4:
            raise ValueError(f"{path}: missing OMC partition table")
        count, = struct.unpack("<I", count_bytes)
        if not 0 < count <= 64:
            raise ValueError(f"{path}: invalid OMC partition count")
        table = stream.read(count * 12)
        base = stream.tell()
        if len(table) != count * 12:
            raise ValueError(f"{path}: truncated OMC partition table")
        model_parts = [(offset, size) for kind, offset, size in struct.iter_unpack("<III", table) if kind == 0]
        if len(model_parts) != 1:
            raise ValueError(f"{path}: missing or ambiguous OMC model definition")
        offset, size = model_parts[0]
        if not size or base + offset + size > path.stat().st_size:
            raise ValueError(f"{path}: invalid OMC model definition bounds")
        stream.seek(base + offset)
        model = _Model.FromString(stream.read(size))
        if not model.graph:
            raise ValueError(f"{path}: missing OMC main graph")
        return model.graph[0]


def read_f32_ports(path):
    """Return (inputs, outputs) as name-to-shape maps from the OMC main graph."""
    graph = _main_graph(path)
    nodes = {node.name: node for node in graph.op}
    if len(nodes) != len(graph.op):
        raise ValueError(f"{path}: duplicate OMC nodes")

    def node_from_edge(edge, kind):
        name, sep, index = edge.rpartition(":")
        node = nodes.get(name)
        if not sep or index != "0" or node is None or node.type != kind:
            raise ValueError(f"{path}: invalid OMC {kind} edge {edge!r}")
        return node

    def add_port(ports, name, descriptor):
        if (not name or name in ports or descriptor.dtype != _F32 or not descriptor.shape.dim or
                any(dim <= 0 for dim in descriptor.shape.dim)):
            raise ValueError(f"{path}: invalid or duplicate float32 port {name!r}")
        ports[name] = list(descriptor.shape.dim)

    inputs, outputs = {}, {}
    for edge in graph.input:
        node = node_from_edge(edge, "Data")
        if len(node.output_desc) != 1 or node.output_desc[0].name not in ("", node.name):
            raise ValueError(f"{path}: unexpected OMC input descriptor {node.name!r}")
        add_port(inputs, node.name, node.output_desc[0])
    if len(graph.output) != 1:
        raise ValueError(f"{path}: expected one OMC NetOutput node")
    node = node_from_edge(graph.output[0], "NetOutput")
    names = list(node.input_name)
    if names != list(node.src_name) or names != [desc.name for desc in node.input_desc]:
        raise ValueError(f"{path}: inconsistent OMC NetOutput descriptors")
    for descriptor in node.input_desc:
        add_port(outputs, descriptor.name, descriptor)
    return inputs, outputs
