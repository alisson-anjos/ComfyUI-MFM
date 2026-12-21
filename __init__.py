"""ComfyUI-MFM: Mesh Face Motion nodes for Google GNM v4 + MiniMax-H3 FaceMotion LoRA."""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from . import agent as _agent, editor as _editor, mesh_picker as _mesh_picker

NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **_mesh_picker.NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **_mesh_picker.NODE_DISPLAY_NAME_MAPPINGS}

_editor.register_routes()
_agent.register_routes()
_mesh_picker.register_routes()
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
