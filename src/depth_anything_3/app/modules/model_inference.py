# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Model inference module for Depth Anything 3 Gradio app.

This module handles all model-related operations including inference,
data processing, and result preparation.
"""

import glob
import os
from typing import Any, Dict, Optional, Tuple
import json
import numpy as np
import torch

from depth_anything_3.api import DepthAnything3
from depth_anything_3.utils.memory import cleanup_cuda_memory
from depth_anything_3.utils.export.glb import export_to_glb
from depth_anything_3.utils.export.gs import export_to_gs_video


class ModelInference:
    """
    Handles model inference and data processing for Depth Anything 3.
    """

    def __init__(self):
        """Initialize the model inference handler."""
        self.model = None

    def initialize_model(self, device: str = "cuda") -> None:
        """
        Initialize the DepthAnything3 model.

        Args:
            device: Device to load the model on
        """
        if self.model is None:
            # Get model directory from environment variable or use default
            model_dir = os.environ.get(
                "DA3_MODEL_DIR", "/dev/shm/da3_models/DA3HF-VITG-METRIC_VITL"
            )
            self.model = DepthAnything3.from_pretrained(model_dir)
            self.model = self.model.to(device)
        else:
            self.model = self.model.to(device)

        self.model.eval()

    def run_inference(
        self,
        target_dir: str,
        filter_black_bg: bool = False,
        filter_white_bg: bool = False,
        process_res_method: str = "upper_bound_resize",
        show_camera: bool = True,
        save_percentage: float = 30.0,
        num_max_points: int = 1_000_000,
        infer_gs: bool = False,
        ref_view_strategy: str = "saddle_balanced",
        gs_trj_mode: str = "extend",
        gs_video_quality: str = "high",
        camera_params_path: Optional[str] = None,
    ) -> Tuple[Any, Dict[int, Dict[str, Any]]]:
        """
        Run DepthAnything3 model inference on images.

        Args:
            target_dir: Directory containing images
            filter_black_bg: Whether to filter black background
            filter_white_bg: Whether to filter white background
            process_res_method: Method for resizing input images
            show_camera: Whether to show camera in 3D view
            save_percentage: Percentage of points to save (0-100)
            num_max_points: Maximum number of points in point cloud
            infer_gs: Whether to infer 3D Gaussian Splatting
            ref_view_strategy: Reference view selection strategy
            gs_trj_mode: Trajectory mode for 3DGS
            gs_video_quality: Video quality for 3DGS

        Returns:
            Tuple of (prediction, processed_data)
        """
        print(f"Processing images from {target_dir}")

        # Device check
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)

        # Initialize model if needed
        self.initialize_model(device)

        # Get image paths
        print("Loading images...")
        image_folder_path = os.path.join(target_dir, "images")
        all_image_paths = sorted(glob.glob(os.path.join(image_folder_path, "*")))

        # Filter for image files
        image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]
        all_image_paths = [
            path
            for path in all_image_paths
            if any(path.lower().endswith(ext) for ext in image_extensions)
        ]

        print(f"Found {len(all_image_paths)} images")
        print(f"All image paths: {all_image_paths}")

        # Use sorted image order (reference view will be selected automatically)
        image_paths = all_image_paths
        print(f"Reference view selection strategy: {ref_view_strategy}")

        if len(image_paths) == 0:
            raise ValueError("No images found. Check your upload.")

        # Map UI options to actual method names
        method_mapping = {"high_res": "lower_bound_resize", "low_res": "upper_bound_resize"}
        actual_method = method_mapping.get(process_res_method, "upper_bound_crop")

        # Run model inference
        print(f"Running inference with method: {actual_method}")
        # Try to load camera params from JSON if available
        # Prioritize uploaded file path if provided
        target_params_path = "camera_params.json"
        if camera_params_path is not None:
             target_params_path = camera_params_path
        
        intrinsics, extrinsics = self._load_camera_params(target_params_path, len(image_paths))
        if intrinsics is not None and extrinsics is not None:
            print(f"Using provided camera parameters from {target_params_path}")

        # Run model inference
        print(f"Running inference with method: {actual_method}")
        with torch.no_grad():
            prediction = self.model.inference(
                image_paths,
                export_dir=None,
                process_res_method=actual_method,
                infer_gs=infer_gs,
                ref_view_strategy=ref_view_strategy,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
            )
        # num_max_points: int = 1_000_000,
        export_to_glb(
            prediction,
            filter_black_bg=filter_black_bg,
            filter_white_bg=filter_white_bg,
            export_dir=target_dir,
            show_cameras=show_camera,
            conf_thresh_percentile=save_percentage,
            num_max_points=int(num_max_points),
        )

        # export to gs video if needed
        if infer_gs:
            mode_mapping = {"extend": "extend", "smooth": "interpolate_smooth"}
            print(f"GS mode: {gs_trj_mode}; Backend mode: {mode_mapping[gs_trj_mode]}")
            export_to_gs_video(
                prediction,
                export_dir=target_dir,
                chunk_size=4,
                trj_mode=mode_mapping.get(gs_trj_mode, "extend"),
                enable_tqdm=True,
                vis_depth="hcat",
                video_quality=gs_video_quality,
            )

        # Save predictions.npz for caching metric depth data
        self._save_predictions_cache(target_dir, prediction)

        # Process results
        processed_data = self._process_results(target_dir, prediction, image_paths)

        # Clean up using centralized memory utilities for consistency with backend
        cleanup_cuda_memory()

        return prediction, processed_data

    def _load_camera_params(self, json_path: str, num_images: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Load camera parameters from JSON file.
        
        Args:
            json_path: Path to the JSON file
            num_images: Number of images to generate params for
            
        Returns:
            Tuple of (intrinsics, extrinsics) or (None, None)
        """
        if not os.path.exists(json_path):
            print(f"Camera params file not found: {json_path}")
            return None, None
            
        try:
            with open(json_path, 'r') as f:
                params = json.load(f)
                
            # Check for new JSON format (rectified_intrinsics/rectified_extrinsics)
            if "rectified_intrinsics" in params and "rectified_extrinsics" in params:
                try:
                    # Parse Intrinsics
                    K = np.array(params["rectified_intrinsics"]["K"])
                    intrinsics = np.tile(K[None], (num_images, 1, 1))
                    
                    # Parse Extrinsics
                    ext_dict = params["rectified_extrinsics"]
                    if "left_camera_4x4" in ext_dict and "right_camera_4x4" in ext_dict:
                        left_ext = np.array(ext_dict["left_camera_4x4"])
                        right_ext = np.array(ext_dict["right_camera_4x4"])
                        
                        # Stack: [Left, Right]
                        # If more than 2 images are processed, we currently only support the first 2 as stereo pair
                        # Or we could replicate them if user wants to use same rig for multiple pairs
                        # But typically this is for 2-view reconstruction.
                        
                        extrinsics = np.tile(np.eye(4)[None], (num_images, 1, 1))
                        if num_images >= 1:
                            extrinsics[0] = left_ext
                        if num_images >= 2:
                            extrinsics[1] = right_ext

                        # Unit Conversion Check
                        # Check translation of right camera relative to left (or just absolute values)
                        # If translation > 1.0 (assuming baseline is usually < 1 meter for typical setups),
                        # treat as cm and convert to meters.
                        # Baseline ~ 6.5cm to 50cm is common. 25.43 -> likely cm.
                        
                        # Check T of right camera
                        tx = right_ext[0, 3]
                        ty = right_ext[1, 3]
                        tz = right_ext[2, 3]
                        trans_norm = np.linalg.norm([tx, ty, tz])
                        
                        if trans_norm > 2.0: # Threshold: 2.0 meters is huge for handheld/desktop stereo. Likely cm.
                            print(f"Detected large translation ({trans_norm:.2f}). assuming CM units. Converting to Meters.")
                            extrinsics[:, :3, 3] /= 100.0
                        
                        print("Loaded rectified camera parameters.")
                        return intrinsics, extrinsics
                except Exception as e:
                    print(f"Error parsing new camera params format: {e}. Falling back to old format.")

            # Parse Intrinsics (Old Format)
            cam_mat = params.get("camera_matrix", {})
            fx = cam_mat.get("fx")
            fy = cam_mat.get("fy")
            cx = cam_mat.get("cx")
            cy = cam_mat.get("cy")
            
            if any(v is None for v in [fx, fy, cx, cy]):
                print("Missing intrinsic parameters in JSON")
                return None, None
                
            K = np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ])
            
            intrinsics = np.tile(K[None], (num_images, 1, 1))
            
            # Parse Extrinsics (Old Format)
            # User specifies: "known 2 cameras parallel, and baseline_cm"
            # We assume a stereo pair (2 images) or linear array
            
            extrinsics = np.tile(np.eye(4)[None], (num_images, 1, 1))
            
            baseline_cm = params.get("baseline_cm")
            
            if baseline_cm is not None and num_images >= 2:
                # Setup proper stereo extrinsics (Right camera relative to Left)
                # Convention: Camera 1 (Left) is at Identity
                # Camera 2 (Right) is translated by -B along X axis in Camera 1's frame (World-to-Camera)
                # Extrinsics matrix is World-to-Camera
                # T_left = I
                # T_right: R=I, t=[-B, 0, 0]
                
                # Convert baseline from cm to meters (as the UI expects meters)
                baseline_m = baseline_cm / 100.0
                
                # Note: This sets Extrinsics[1] to have tx = -baseline
                # If there are more than 2, we should probably check if it's a sequence or what.
                # For now, applying to index 1.
                
                extrinsics[1, 0, 3] = -baseline_m
                
                print(f"Loaded stereo parameters with baseline: {baseline_cm} cm ({baseline_m} m)")
            
            return intrinsics, extrinsics
            
        except Exception as e:
            print(f"Error loading camera params: {e}")
            return None, None

    def _save_predictions_cache(self, target_dir: str, prediction: Any) -> None:
        """
        Save predictions data to predictions.npz for caching.

        Args:
            target_dir: Directory to save the cache
            prediction: Model prediction object
        """
        try:
            output_file = os.path.join(target_dir, "predictions.npz")

            # Build save dict with prediction data
            save_dict = {}

            # Save processed images if available
            if prediction.processed_images is not None:
                save_dict["images"] = prediction.processed_images

            # Save depth data
            if prediction.depth is not None:
                save_dict["depths"] = np.round(prediction.depth, 6)

            # Save confidence if available
            if prediction.conf is not None:
                save_dict["conf"] = np.round(prediction.conf, 2)

            # Save camera parameters
            if prediction.extrinsics is not None:
                save_dict["extrinsics"] = prediction.extrinsics
            if prediction.intrinsics is not None:
                save_dict["intrinsics"] = prediction.intrinsics

            # Save to file
            np.savez_compressed(output_file, **save_dict)
            print(f"Saved predictions cache to: {output_file}")

        except Exception as e:
            print(f"Warning: Failed to save predictions cache: {e}")

    def _process_results(
        self, target_dir: str, prediction: Any, image_paths: list
    ) -> Dict[int, Dict[str, Any]]:
        """
        Process model results into structured data.

        Args:
            target_dir: Directory containing results
            prediction: Model prediction object
            image_paths: List of input image paths

        Returns:
            Dictionary containing processed data for each view
        """
        processed_data = {}

        # Read generated depth visualization files
        depth_vis_dir = os.path.join(target_dir, "depth_vis")

        if os.path.exists(depth_vis_dir):
            depth_files = sorted(glob.glob(os.path.join(depth_vis_dir, "*.jpg")))
            for i, depth_file in enumerate(depth_files):
                # Use processed images directly from API
                processed_image = None
                if prediction.processed_images is not None and i < len(
                    prediction.processed_images
                ):
                    processed_image = prediction.processed_images[i]

                processed_data[i] = {
                    "depth_image": depth_file,
                    "image": processed_image,
                    "original_image_path": image_paths[i] if i < len(image_paths) else None,
                    "depth": prediction.depth[i] if i < len(prediction.depth) else None,
                    "intrinsics": (
                        prediction.intrinsics[i]
                        if prediction.intrinsics is not None and i < len(prediction.intrinsics)
                        else None
                    ),
                    "mask": None,  # No mask information available
                }

        return processed_data

    # cleanup() removed: call cleanup_cuda_memory() directly where needed.
