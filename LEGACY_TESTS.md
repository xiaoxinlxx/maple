遗留套件总数=44  需真机=6  断言过时=5  离线通过=33
（`unittest discover -s tests` 契约 = 29 套，全部 OK；本文件只登记**不在名单内**的 tools/ 遗留件）

## A. 需真机（LIVE，不属于离线单测，`unittest discover` 不应包含）
- tools/test_diagonal_grab  exit=124  120.0s  （依赖 WindowManager/InterceptionDriver/ScreenCapture）
- tools/test_path_fsm  exit=124  120.0s  （依赖 WindowManager/InterceptionDriver/ScreenCapture）
- tools/test_rope  exit=2  0.3s  （依赖 WindowManager/InterceptionDriver/ScreenCapture）
- tools/test_rope3  exit=1  0.5s  （依赖 WindowManager/InterceptionDriver/ScreenCapture）
- tools/test_rope_axis_walk  exit=124  120.0s  （依赖 WindowManager/InterceptionDriver/ScreenCapture）
- tools/test_rope_grab_rate  exit=124  120.0s  （依赖 WindowManager/InterceptionDriver/ScreenCapture）

## B. 断言过时（STALE，编码 C-2xx 之前的旧口径）
- tools/test_land_confirm  exit=1  —— LAND_RESID_PX 45→52（C-221）
- tools/test_path_fsm_hop  exit=1  —— replan 时机与 VERIFY 提前判定（C-233/C-228）
- tools/test_platform_resolve  exit=1  —— 滞回口径（C-228/229 同层约束）
- tools/test_takeoff_clamp  exit=1  —— _clamp_takeoff 边距（C-221 JUMP_* 改 10px / C-230 台旁绳）
- tools/test_walk_domain  exit=1  —— 同层接缝判定（C-220/C-234）

## C. 离线可跑且通过的遗留件（33 套，不属 `unittest discover` 名单）
- tools/test_anchor_locate.py  0.3s
- tools/test_climb_alt_land.py  0.7s
- tools/test_climb_chain.py  45.3s
- tools/test_climb_fsm.py  2.5s
- tools/test_climb_reanchor.py  0.0s
- tools/test_climb_top.py  0.5s
- tools/test_climb_visual.py  0.0s
- tools/test_combat_kalman.py  0.3s
- tools/test_debug_overlay.py  1.2s
- tools/test_dj_guard.py  3.2s
- tools/test_down_jump.py  61.2s
- tools/test_jump_reach_guard.py  0.1s
- tools/test_loc_freeze.py  0.3s
- tools/test_locate_watchdog.py  0.2s
- tools/test_mem_verify.py  0.3s
- tools/test_minimap_modes.py  0.3s
- tools/test_offline_map_load.py  0.5s
- tools/test_path_fsm_downjump.py  11.1s
- tools/test_path_fsm_sim.py  9.5s
- tools/test_path_to_top.py  25.0s
- tools/test_patrol_recover_sim.py  5.3s
- tools/test_perf_paths.py  0.9s
- tools/test_plan_perf.py  0.8s
- tools/test_player_detector.py  1.4s
- tools/test_preview_switch.py  0.3s
- tools/test_recover_live.py  73.3s
- tools/test_rope2.py  24.1s
- tools/test_rope4.py  5.7s
- tools/test_rope_dismount.py  49.0s
- tools/test_route_up.py  0.5s
- tools/test_runjump_calib.py  88.5s
- tools/test_scrolled_match.py  0.3s
- tools/test_templates_unified.py  0.8s
