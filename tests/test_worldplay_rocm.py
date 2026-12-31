"""CPU-only checks for the pieces of worldplay_rocm that re-derive upstream behaviour."""
import ast
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
import worldplay_rocm as wp
from worldplay_rocm import Move


def upstream_pose_functions():
    """Load upstream pose helpers without importing the HunyuanVideo pipeline around them."""
    spec = importlib.util.spec_from_file_location(
        "generate_custom_trajectory", wp.UPSTREAM / "hyvideo" / "generate_custom_trajectory.py"
    )
    trajectory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trajectory)
    wanted = {"one_hot_to_one_dimension", "parse_pose_string", "pose_string_to_json", "pose_to_input"}
    tree = ast.parse((wp.UPSTREAM / "hyvideo" / "generate.py").read_text())
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "mapping")
    ]
    namespace = {
        "np": np,
        "torch": torch,
        "json": json,
        "R": Rotation,
        "generate_camera_trajectory_local": trajectory.generate_camera_trajectory_local,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), "upstream", "exec"), namespace)
    return namespace


class PoseTest(unittest.TestCase):
    def test_step_by_step_camera_matches_upstream_trajectory(self):
        upstream = upstream_pose_functions()
        for pose in ("w-31", "w-3, right-1, d-4", "s-5, left-6, a-3, down-2, up-7, w-8"):
            pose_json = upstream["pose_string_to_json"](pose)
            viewmats, intrinsics, labels = upstream["pose_to_input"](pose_json, len(pose_json))

            c2w = np.eye(4)
            ours_viewmats, ours_labels = [np.eye(4)], [0]
            for move in wp.parse_pose(pose):
                previous, c2w = c2w, wp.advance_camera(c2w, move)
                ours_viewmats.append(np.linalg.inv(c2w))
                ours_labels.append(wp.action_label(previous, c2w))

            np.testing.assert_allclose(np.array(ours_viewmats), viewmats.numpy(), atol=1e-12)
            self.assertEqual(ours_labels, labels.tolist())
            np.testing.assert_allclose(intrinsics.numpy(), np.broadcast_to(wp.INTRINSIC, intrinsics.shape))

    def test_combined_keys_use_upstream_combined_classes(self):
        start = np.eye(4)
        forward_and_turn_right = wp.advance_camera(start, wp.Move(forward=1, yaw=1))
        self.assertEqual(wp.action_label(start, forward_and_turn_right), 1 * 9 + 1)
        back_left_looking_down = wp.advance_camera(start, wp.Move(forward=-1, right=-1, pitch=-1))
        self.assertEqual(wp.action_label(start, back_left_looking_down), 8 * 9 + 4)


class StripConvTest(unittest.TestCase):
    def test_strips_reproduce_the_full_convolution(self):
        torch.manual_seed(0)
        conv = torch.nn.Conv3d(6, 5, 3).double()
        x = torch.randn(1, 6, 5, 37, 21, dtype=torch.double)
        expected = conv(x)
        row_bytes = 6 * 27 * 3 * 19 * 4
        for strips in (2, 4, 35, 1000):
            wp.bound_conv3d_workspace(conv, budget_bytes=35 * row_bytes // strips)
            torch.testing.assert_close(conv(x), expected, rtol=0, atol=1e-12)


class KeyLatchTest(unittest.TestCase):
    """Keys are sampled once per chunk, which can take many seconds to generate."""

    def setUp(self):
        self.controller = server.Controller({"engine": None, "gpu": None, "scenes": {}, "max_chunks": 1}, socket=None)

    def keys(self, **move):
        self.controller.receive({"type": "keys", **move})

    def test_key_tapped_while_a_chunk_generates_moves_exactly_once(self):
        self.keys(forward=1)
        self.keys()
        self.assertEqual(self.controller.next_move(), Move(forward=1))
        self.assertIsNone(self.controller.next_move())

    def test_held_key_keeps_moving_until_released(self):
        self.keys(yaw=-1)
        self.assertEqual(self.controller.next_move(), Move(yaw=-1))
        self.assertEqual(self.controller.next_move(), Move(yaw=-1))
        self.keys()
        self.assertIsNone(self.controller.next_move())

    def test_releasing_two_keys_one_after_the_other_adds_no_extra_move(self):
        self.keys(forward=1, yaw=1)
        self.assertEqual(self.controller.next_move(), Move(forward=1, yaw=1))
        self.keys(yaw=1)
        self.keys()
        self.assertIsNone(self.controller.next_move())

    def test_idle_world_keeps_evolving_only_when_asked(self):
        self.assertIsNone(self.controller.next_move())
        self.controller.receive({"type": "evolve", "on": True})
        self.assertEqual(self.controller.next_move(), Move())


if __name__ == "__main__":
    unittest.main()
