"""HandsOn v1.1 observation and action adapter."""

import numpy as np

from gamma_brain.dataloader import geometry
from gamma_brain.dataloader.geometry import CAMERAS, SLOT_MASK, UNIFY_MAP, VIEW_IDS


def require(cfg, **expected):
    for key, value in expected.items():
        if cfg[key] != value:
            raise ValueError(f"Expected {key}={value!r}, got {cfg[key]!r}")


def checkpoint_contract(cfg):
    dl = cfg.dataloader
    require(
        dl,
        type="handson",
        action_mode="eef",
        action_profile=geometry.PROFILE,
        align_state_action_layout=True,
        unify_action=True,
        unify_action_map=UNIFY_MAP,
        unify_state_map=UNIFY_MAP,
        num_frames=33,
        video_stride=4,
        multiview=True,
        camera_layout=list(CAMERAS),
        history_num_tubelets=0,
        history_frames=1,
        history_stride=16,
        render_stride=16,
        action_horizon=16,
        front_resolution=[384, 224],
        wrist_resolution=[384, 224],
        norm_stats_file="norm_stats.json",
        per_horizon_xyz=True,
        action_normalize_mode="quantile",
        state_normalize_mode="quantile",
        quantile_clip=5.0,
    )
    require(
        cfg.model.architecture,
        framework="joint_pretrain",
        variant="vjepa",
        state_dim=120,
        action_dim=120,
        video_prediction_type="x",
        action_prediction_type="x",
        bridge_interval=1,
        use_proprioception=True,
        action_scale=1.0,
        attention_mask_mode="mutual",
        video_attention_mask_mode="clean_condition_causal",
        strict_action_padding_mask=True,
    )
    vb = cfg.model.video_backbone
    require(
        vb, name="wan22_style_5b", text_encoder_type="umt5-xxl", shift_video=42.0, text_embedding_dir=None
    )
    require(
        vb.encoder,
        name="vjepa21",
        model_path=None,
        vjepa21_forward="video",
        use_avg_t_pooling=False,
        use_wan_style_patch_grid=True,
        history_num_tubelets=0,
        seperate_encode_view=True,
        max_num_views=3,
        num_camera_roles=9,
        view_ids=list(VIEW_IDS),
        add_input_bottleneck=True,
        bottleneck_dim=256,
        front_resolution=[384, 224],
        wrist_resolution=[384, 224],
    )
    require(
        vb.dit_config,
        dim=3072,
        ffn_dim=14336,
        num_heads=24,
        num_layers=30,
        text_dim=4096,
        freq_dim=256,
        eps=1e-6,
        has_image_input=False,
        seperated_timestep=True,
        require_vae_embedding=False,
        require_clip_embedding=False,
        fuse_vae_embedding_in_latents=True,
    )
    require(cfg.model.action_backbone, dim=1024, ffn_dim=4096, shift_action=5.0)
    return dict(
        benchmark="handson",
        protocol_version=2,
        model_dim=120,
        representation="world_palm_command_eef52_v1",
        wire_state_dim=52,
        wire_action_dim=52,
        compact_dim=58,
        horizon=dl.num_frames - 1,
        action_profile=geometry.PROFILE,
        rot6d="column0_then_column1_identity_normalization",
        action_normalize_mode=dl.action_normalize_mode,
        state_normalize_mode=dl.state_normalize_mode,
        unify_map=UNIFY_MAP,
        camera_layout=list(CAMERAS),
        view_ids=list(VIEW_IDS),
        front_resolution=list(dl.front_resolution),
        wrist_resolution=list(dl.wrist_resolution),
        history_frames=dl.history_frames,
        history_stride=dl.history_stride,
        render_stride=dl.render_stride,
        action_horizon=dl.action_horizon,
        control_fps=30,
        degenerate_rot6d="error",
        align_state_action_layout=True,
        **geometry.GEOMETRY,
    )


def prepare_observation(state):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (52,) or not np.isfinite(state).all():
        raise ValueError("Expected measured right26,left26 EEF52")
    return {
        "raw_state": state.copy(),
        "state": geometry.encode_state(state),
        "view_ids": VIEW_IDS,
        "active_action_mask": SLOT_MASK.copy(),
    }
