extends LabBase
## Lab 1.6: Unsupervised Learning — K-Means Clustering (Animated Auto-Iteration),
## PCA 2D -> 1D (Dedicated 1D Reduced Output View), and PCA 3D -> 2D (3D SubViewport + Live 2D Output).

const PCA3DViewScript := preload("res://scripts/labs/pca_3d_view.gd")

enum Mode { KMEANS, PCA_2D, PCA_3D }

var _canvas_2d_panel: PanelContainer
var _canvas: Control
var _pca3d_split: HBoxContainer
var _vp_container: SubViewportContainer
var _viewport: SubViewport
var _pca3d_view: Node3D
var _pca3d_out_canvas: Control

var _mode_opt: OptionButton
var _preset_opt: OptionButton
var _k_slider: HSlider
var _k_lbl: Label
var _km_play_btn: Button
var _angle_slider: HSlider
var _angle_lbl: Label
var _pca_scan_btn: Button
var _pitch3_slider: HSlider
var _pitch3_lbl: Label
var _yaw3_slider: HSlider
var _yaw3_lbl: Label
var _pca3_scan_btn: Button

var _km_box: VBoxContainer
var _pca_box: VBoxContainer
var _pca3_box: VBoxContainer
var _stats_rtl: RichTextLabel

var _mode: int = Mode.KMEANS
var _preset_idx: int = 0

# K-Means state
var _pts: Array[Vector2] = []
var _assign: PackedInt32Array = PackedInt32Array()
var _k_count: int = 3
var _centroids: Array[Vector2] = []
var _centroid_trails: Array = []
var _km_phase: int = 0
var _km_iter: int = 0
var _km_converged: bool = false
var _km_auto: bool = false
var _km_timer: float = 0.0
var _km_tween: Tween = null
var _drag_centroid: int = -1

# PCA 2D -> 1D state
var _pca_pts: Array[Vector2] = []
var _pca_angle: float = 0.20
var _pca_opt_angle: float = 0.65
var _pca_total_var: float = 1.0
var _pca_proj_var: float = 0.5
var _pca_recon_err: float = 0.5
var _pca_tween: Tween = null
var _pca_scanning: bool = false
var _pca_scan_traveled: float = 0.0
var _dragging_axis: bool = false

# PCA 3D -> 2D state
var _pts3: Array[Vector3] = []
var _cols3: Array[Color] = []
var _opt_u1: Vector3 = Vector3.RIGHT
var _opt_u2: Vector3 = Vector3.UP
var _opt_normal: Vector3 = Vector3.BACK
var _plane_pitch: float = 0.35     # rad
var _plane_yaw: float = 0.25       # rad
var _opt_pitch: float = 0.0
var _opt_yaw: float = 0.0
var _pca3_total_var: float = 1.0
var _pca3_proj_var: float = 0.5
var _pca3_recon_err: float = 0.5
var _pca3_tween: Tween = null
var _pca3_scanning: bool = false
var _pca3_scan_t: float = 0.0
var _orbit3_dragging: bool = false

var _rng := RandomNumberGenerator.new()

const CLUSTER_COLS: Array[Color] = [
	Color("#38BDF8"),
	Color("#34D399"),
	Color("#FBBF24"),
	Color("#FB7185"),
	Color("#A78BFA")
]


func get_lab_id() -> String:
	return "lab_05b"


func get_lab_title() -> String:
	return "1.6 无监督学习 · K-Means 与 PCA"


func _ready() -> void:
	_build_ui()
	_load_kmeans_preset(0)
	_generate_pca_data(0)
	_generate_pca3_data(0)
	_switch_mode(Mode.KMEANS)


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Stage Holder (switches between 2D canvas and 3D+2D PCA split) ---
	var stage_area := Control.new()
	stage_area.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	stage_area.size_flags_vertical = Control.SIZE_EXPAND_FILL
	hbox.add_child(stage_area)

	# A) 2D Stage Panel (for K-Means & PCA 2D->1D)
	_canvas_2d_panel = PanelContainer.new()
	_canvas_2d_panel.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas_2d_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	stage_area.add_child(_canvas_2d_panel)

	var wrap := Control.new()
	wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_canvas_2d_panel.add_child(wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.mouse_filter = Control.MOUSE_FILTER_STOP
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	wrap.add_child(_canvas)

	var c_help := HelpBadge.new(
		"画布直接交互指南",
		"K-Means 可拖拽质心/自动迭代；PCA 2D 可转轴看下方 1D 输出；切至 3D 模式可旋转三维点云。",
		"[b][color=#38BDF8]交互方式[/color][/b]\n• [b]K-Means 聚类[/b]：拖动带白环质心实时重绘 Voronoi 领地，点击「▶ 自动迭代收敛」看平滑收敛动画。\n• [b]PCA 2D → 1D[/b]：拖动旋转金色投影轴 u，下方实时呈现压缩后的一维新坐标 z = xᵀu 与密度分布。\n• [b]PCA 3D → 2D[/b]：左键拖拽旋转 3D 点云观察半透明投影面与误差垂线，右侧实时展示降维后的 2D 新平面 (z₁, z₂)！"
	)
	c_help.anchor_left = 1.0
	c_help.anchor_right = 1.0
	c_help.offset_left = -28
	c_help.offset_right = -6
	c_help.offset_top = 6
	c_help.offset_bottom = 28
	wrap.add_child(c_help)

	# B) 3D -> 2D PCA Split Stage (hidden unless Mode.PCA_3D)
	_pca3d_split = HBoxContainer.new()
	_pca3d_split.set_anchors_preset(Control.PRESET_FULL_RECT)
	_pca3d_split.add_theme_constant_override("separation", 10)
	_pca3d_split.visible = false
	stage_area.add_child(_pca3d_split)

	var vp_panel := PanelContainer.new()
	vp_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vp_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vp_panel.size_flags_stretch_ratio = 1.35
	vp_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.028, 0.038, 0.068, 1.0), Palette.PANEL_BORDER, 10, 1
	))
	_pca3d_split.add_child(vp_panel)

	var vp_wrap := Control.new()
	vp_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vp_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vp_panel.add_child(vp_wrap)

	_vp_container = SubViewportContainer.new()
	_vp_container.set_anchors_preset(Control.PRESET_FULL_RECT)
	_vp_container.stretch = true
	_vp_container.mouse_filter = Control.MOUSE_FILTER_STOP
	_vp_container.gui_input.connect(_on_3d_input)
	vp_wrap.add_child(_vp_container)

	_viewport = SubViewport.new()
	_viewport.own_world_3d = true
	_viewport.msaa_3d = Viewport.MSAA_4X
	_viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	_vp_container.add_child(_viewport)

	_pca3d_view = PCA3DViewScript.new()
	_viewport.add_child(_pca3d_view)

	var hud3 := RichTextLabel.new()
	hud3.bbcode_enabled = true
	hud3.fit_content = true
	hud3.scroll_active = false
	hud3.mouse_filter = Control.MOUSE_FILTER_IGNORE
	hud3.position = Vector2(12, 8)
	hud3.size = Vector2(400, 44)
	hud3.add_theme_font_size_override("normal_font_size", 12)
	hud3.text = (
		"[b][color=%s]① 原始 3D 特征空间 (x₁, x₂, x₃)[/color][/b]  ·  左键拖拽旋转\n" +
		"[color=%s]■ 投影平面 (u₁, u₂)[/color]   [color=%s]— 垂直误差线[/color]   [color=%s]● 投影落点[/color]"
	) % [Palette.HEX_TEXT, Palette.HEX_GOLD, Palette.HEX_CORAL, Palette.HEX_GOLD]
	vp_wrap.add_child(hud3)

	var cam_rst := Button.new()
	cam_rst.text = "重置视角"
	cam_rst.anchor_left = 1.0
	cam_rst.anchor_right = 1.0
	cam_rst.offset_left = -90
	cam_rst.offset_right = -8
	cam_rst.offset_top = 8
	cam_rst.offset_bottom = 34
	cam_rst.focus_mode = Control.FOCUS_NONE
	cam_rst.pressed.connect(func() -> void: _pca3d_view.reset_camera())
	vp_wrap.add_child(cam_rst)

	var out2_panel := PanelContainer.new()
	out2_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	out2_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	out2_panel.size_flags_stretch_ratio = 0.90
	out2_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	_pca3d_split.add_child(out2_panel)

	_pca3d_out_canvas = Control.new()
	_pca3d_out_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_pca3d_out_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_pca3d_out_canvas.clip_contents = true
	_pca3d_out_canvas.draw.connect(_on_pca3d_out_draw)
	out2_panel.add_child(_pca3d_out_canvas)

	# --- Right Sidebar: Compact 280px ---
	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(280, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_child(scroll)

	var svb := VBoxContainer.new()
	svb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	svb.add_theme_constant_override("separation", 8)
	scroll.add_child(svb)

	svb.add_child(Palette.make_section_header(
		"无监督任务模式", Palette.CYAN,
		"聚类与 2D / 3D 主成分降维",
		"在 K-Means 聚类、PCA 2D→1D 与 PCA 3D→2D 之间切换，感受高维数据降维本质。",
		"在医学基础模型中，病理切片或单细胞特征往往高达几百上千维：\n• [b]K-Means[/b]：无标签自动划分潜在亚型集群。\n• [b]PCA 2D → 1D[/b]：把平面点云压成一条数轴。\n• [b]PCA 3D → 2D[/b]：把三维倾斜薄饼状点云精准投影到最优二维主平面 (PC1, PC2)，既去掉冗余噪声维度，又把隐藏的两类亚群清晰展开！"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① K-Means 聚类", Mode.KMEANS)
	_mode_opt.add_item("② PCA 2D → 1D 降维", Mode.PCA_2D)
	_mode_opt.add_item("③ PCA 3D → 2D 降维", Mode.PCA_3D)
	_mode_opt.select(Mode.KMEANS)
	_mode_opt.item_selected.connect(_switch_mode)
	svb.add_child(_mode_opt)

	svb.add_child(HSeparator.new())

	# --- K-Means Controls ---
	_km_box = VBoxContainer.new()
	_km_box.add_theme_constant_override("separation", 7)
	svb.add_child(_km_box)

	_km_box.add_child(Palette.make_section_header(
		"数据分布预设", Palette.EMERALD,
		"K-Means 的球形假设边界",
		"切换「同心环」可直观看到 K-Means 为何只擅长凸球形团块，切不开环形结构。",
		"K-Means 用欧氏距离划分线性 Voronoi 区域，因此面对「① 三团分明」表现完美，但面对「③ 同心环」会强行切成扇形。"
	))

	_preset_opt = Palette.make_option_button()
	_preset_opt.add_item("① 三团分明", 0)
	_preset_opt.add_item("② 四群混合", 1)
	_preset_opt.add_item("③ 同心环陷阱", 2)
	_preset_opt.select(0)
	_preset_opt.item_selected.connect(_load_kmeans_preset)
	_km_box.add_child(_preset_opt)

	var k_hdr := Palette.make_param_header("聚类数 K", Palette.GOLD)
	_km_box.add_child(k_hdr["row"])
	_k_lbl = k_hdr["value_label"]

	_k_slider = HSlider.new()
	_k_slider.min_value = 2
	_k_slider.max_value = 5
	_k_slider.step = 1
	_k_slider.value = _k_count
	_k_slider.value_changed.connect(func(v: float) -> void:
		_k_count = int(v)
		_init_random_centroids()
	)
	_km_box.add_child(_k_slider)

	_km_play_btn = Button.new()
	_km_play_btn.text = "▶ 自动迭代收敛"
	_km_play_btn.toggle_mode = true
	_km_play_btn.focus_mode = Control.FOCUS_NONE
	_km_play_btn.toggled.connect(func(v: bool) -> void:
		_km_auto = v
		_km_timer = 0.0
		if v and _km_converged:
			_init_random_centroids()
			_km_auto = true
			_km_play_btn.set_pressed_no_signal(true)
		_km_play_btn.text = "⏸ 暂停迭代" if _km_auto else "▶ 自动迭代收敛"
	)
	_km_box.add_child(_km_play_btn)

	var km_row := HBoxContainer.new()
	km_row.add_theme_constant_override("separation", 6)
	_km_box.add_child(km_row)

	var b_step := Button.new()
	b_step.text = "交替一步"
	b_step.focus_mode = Control.FOCUS_NONE
	b_step.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_step.pressed.connect(func() -> void:
		_stop_km_auto()
		step_forward()
	)
	km_row.add_child(b_step)

	var b_reinit := Button.new()
	b_reinit.text = "重撒质心"
	b_reinit.focus_mode = Control.FOCUS_NONE
	b_reinit.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_reinit.pressed.connect(_init_random_centroids)
	km_row.add_child(b_reinit)

	# --- PCA 2D -> 1D Controls ---
	_pca_box = VBoxContainer.new()
	_pca_box.visible = false
	_pca_box.add_theme_constant_override("separation", 7)
	svb.add_child(_pca_box)

	var ang_hdr := Palette.make_param_header(
		"投影轴角度 θ", Palette.GOLD,
		"最大方差 = 最小重构误差",
		"根据勾股定理：总方差 = 轴上投影方差 + 垂直误差平方和（恒定不变）！",
		"[b][color=#FBBF24]3Blue1Brown 经典几何直觉[/color][/b]\n旋转投影轴 u 时：下方 1D 降维输出铺得[b]最宽[/b]（方差最大）的瞬间，上方珊瑚色垂直误差线必然[b]最短[/b]（信息损失最小），即第一主成分 [b]PC1[/b]。"
	)
	_pca_box.add_child(ang_hdr["row"])
	_angle_lbl = ang_hdr["value_label"]

	_angle_slider = HSlider.new()
	_angle_slider.min_value = 0.0
	_angle_slider.max_value = 180.0
	_angle_slider.step = 1.0
	_angle_slider.value = rad_to_deg(_pca_angle)
	_angle_slider.value_changed.connect(func(v: float) -> void:
		_stop_pca_scan()
		_pca_angle = deg_to_rad(v)
		_recompute_pca_metrics()
		pulse_symbol("u", 0.5)
	)
	_pca_box.add_child(_angle_slider)

	_pca_scan_btn = Button.new()
	_pca_scan_btn.text = "▶ 自动扫描寻优 PC1"
	_pca_scan_btn.toggle_mode = true
	_pca_scan_btn.focus_mode = Control.FOCUS_NONE
	_pca_scan_btn.toggled.connect(func(v: bool) -> void:
		_pca_scanning = v
		_pca_scan_traveled = 0.0
		_pca_scan_btn.text = "⏸ 停止扫描" if v else "▶ 自动扫描寻优 PC1"
	)
	_pca_box.add_child(_pca_scan_btn)

	var pca_row := HBoxContainer.new()
	pca_row.add_theme_constant_override("separation", 6)
	_pca_box.add_child(pca_row)

	var b_align := Button.new()
	b_align.text = "直达 PC1"
	b_align.focus_mode = Control.FOCUS_NONE
	b_align.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_align.pressed.connect(step_forward)
	pca_row.add_child(b_align)

	var b_newcloud := Button.new()
	b_newcloud.text = "换一组点云"
	b_newcloud.focus_mode = Control.FOCUS_NONE
	b_newcloud.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_newcloud.pressed.connect(func() -> void:
		_stop_pca_scan()
		_generate_pca_data(_rng.randi_range(1, 999))
		_recompute_pca_metrics()
	)
	pca_row.add_child(b_newcloud)

	# --- PCA 3D -> 2D Controls ---
	_pca3_box = VBoxContainer.new()
	_pca3_box.visible = false
	_pca3_box.add_theme_constant_override("separation", 7)
	svb.add_child(_pca3_box)

	var p3_hdr := Palette.make_param_header(
		"平面俯仰角 φ", Palette.GOLD,
		"3D → 2D 寻找最佳切片平面",
		"倾斜二维投影平面，观察 3D 误差垂线缩短的同时，右侧 2D 降维图如何把两类样本清晰分开！",
		"三维数据分布在一个倾斜的“薄饼”子空间中（青色与绿色两簇亚群位于平面内）。\n• 若投影面角度选错，两簇在 2D 输出里会挤在一起互相重叠。\n• 点击「直达最优主平面」后，平面精准贴合 (PC1, PC2)，丢弃第 3 个噪声维度却保留 ~96% 的总方差，两类亚群在 2D 图中彻底分明！"
	)
	_pca3_box.add_child(p3_hdr["row"])
	_pitch3_lbl = p3_hdr["value_label"]

	_pitch3_slider = HSlider.new()
	_pitch3_slider.min_value = -85.0
	_pitch3_slider.max_value = 85.0
	_pitch3_slider.step = 1.0
	_pitch3_slider.value = rad_to_deg(_plane_pitch)
	_pitch3_slider.value_changed.connect(func(v: float) -> void:
		_stop_pca3_scan()
		_plane_pitch = deg_to_rad(v)
		_recompute_pca3_metrics()
		pulse_symbol("U", 0.5)
	)
	_pca3_box.add_child(_pitch3_slider)

	var y3_hdr := Palette.make_param_header("平面偏航角 ψ", Palette.VIOLET)
	_pca3_box.add_child(y3_hdr["row"])
	_yaw3_lbl = y3_hdr["value_label"]

	_yaw3_slider = HSlider.new()
	_yaw3_slider.min_value = -180.0
	_yaw3_slider.max_value = 180.0
	_yaw3_slider.step = 1.0
	_yaw3_slider.value = rad_to_deg(_plane_yaw)
	_yaw3_slider.value_changed.connect(func(v: float) -> void:
		_stop_pca3_scan()
		_plane_yaw = deg_to_rad(v)
		_recompute_pca3_metrics()
		pulse_symbol("U", 0.5)
	)
	_pca3_box.add_child(_yaw3_slider)

	_pca3_scan_btn = Button.new()
	_pca3_scan_btn.text = "▶ 自动扫描主平面"
	_pca3_scan_btn.toggle_mode = true
	_pca3_scan_btn.focus_mode = Control.FOCUS_NONE
	_pca3_scan_btn.toggled.connect(func(v: bool) -> void:
		_pca3_scanning = v
		_pca3_scan_t = 0.0
		_pca3_scan_btn.text = "⏸ 停止扫描" if v else "▶ 自动扫描主平面"
	)
	_pca3_box.add_child(_pca3_scan_btn)

	var p3_row := HBoxContainer.new()
	p3_row.add_theme_constant_override("separation", 6)
	_pca3_box.add_child(p3_row)

	var b_align3 := Button.new()
	b_align3.text = "对齐主平面"
	b_align3.focus_mode = Control.FOCUS_NONE
	b_align3.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_align3.pressed.connect(step_forward)
	p3_row.add_child(b_align3)

	var b_new3 := Button.new()
	b_new3.text = "换一组3D点"
	b_new3.focus_mode = Control.FOCUS_NONE
	b_new3.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_new3.pressed.connect(func() -> void:
		_stop_pca3_scan()
		_generate_pca3_data(_rng.randi_range(1, 999))
		_recompute_pca3_metrics()
	)
	p3_row.add_child(b_new3)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("实时量化指标", Palette.VIOLET))

	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_stats_rtl)


func _stop_km_auto() -> void:
	_km_auto = false
	if _km_play_btn != null:
		_km_play_btn.set_pressed_no_signal(false)
		_km_play_btn.text = "▶ 自动迭代收敛"


func _stop_pca_scan() -> void:
	_pca_scanning = false
	if _pca_scan_btn != null:
		_pca_scan_btn.set_pressed_no_signal(false)
		_pca_scan_btn.text = "▶ 自动扫描寻优 PC1"


func _stop_pca3_scan() -> void:
	_pca3_scanning = false
	if _pca3_scan_btn != null:
		_pca3_scan_btn.set_pressed_no_signal(false)
		_pca3_scan_btn.text = "▶ 自动扫描主平面"


func _switch_mode(m: int) -> void:
	_mode = m
	_stop_km_auto()
	_stop_pca_scan()
	_stop_pca3_scan()
	_km_box.visible = (m == Mode.KMEANS)
	_pca_box.visible = (m == Mode.PCA_2D)
	_pca3_box.visible = (m == Mode.PCA_3D)
	_canvas_2d_panel.visible = (m != Mode.PCA_3D)
	_pca3d_split.visible = (m == Mode.PCA_3D)

	if m == Mode.KMEANS:
		_update_kmeans_metrics()
		_canvas.queue_redraw()
	elif m == Mode.PCA_2D:
		_recompute_pca_metrics()
	else:
		_recompute_pca3_metrics()


# --- K-Means Logic ---
func _load_kmeans_preset(idx: int) -> void:
	_preset_idx = idx
	_pts.clear()
	_rng.seed = 303 + idx * 19
	if idx == 0:
		var centers := [Vector2(-0.62, 0.45), Vector2(0.58, 0.38), Vector2(0.05, -0.58)]
		for c in centers:
			for _i in range(22):
				_pts.append(Vector2(clampf(c.x + _rng.randfn(0.0, 0.19), -1.0, 1.0), clampf(c.y + _rng.randfn(0.0, 0.19), -1.0, 1.0)))
		_k_count = 3
	elif idx == 1:
		var centers := [Vector2(-0.62, 0.52), Vector2(0.55, 0.48), Vector2(-0.48, -0.52), Vector2(0.58, -0.45)]
		for c in centers:
			for _i in range(18):
				_pts.append(Vector2(clampf(c.x + _rng.randfn(0.0, 0.22), -1.0, 1.0), clampf(c.y + _rng.randfn(0.0, 0.22), -1.0, 1.0)))
		_k_count = 4
	else:
		for i in range(28):
			var a := float(i) / 28.0 * TAU
			var r := _rng.randf_range(0.05, 0.24)
			_pts.append(Vector2(cos(a) * r, sin(a) * r))
		for i in range(44):
			var a := float(i) / 44.0 * TAU
			var r := _rng.randf_range(0.72, 0.88)
			_pts.append(Vector2(cos(a) * r, sin(a) * r))
		_k_count = 2
	_k_slider.set_value_no_signal(_k_count)
	_init_random_centroids()


func _init_random_centroids() -> void:
	_stop_km_auto()
	if _km_tween != null and _km_tween.is_valid():
		_km_tween.kill()
	_k_lbl.text = "K = %d" % _k_count
	_centroids.clear()
	_centroid_trails.clear()
	_km_phase = 0
	_km_iter = 0
	_km_converged = false
	for _k in range(_k_count):
		var c := Vector2(_rng.randf_range(-0.78, 0.78), _rng.randf_range(-0.78, 0.78))
		_centroids.append(c)
		_centroid_trails.append([c])
	_assign.resize(_pts.size())
	_assign_points()
	_update_kmeans_metrics()
	_canvas.queue_redraw()


func _assign_points() -> void:
	_assign.resize(_pts.size())
	for i in range(_pts.size()):
		var best_k := 0
		var best_d := 1e9
		for k in range(_centroids.size()):
			var d := _pts[i].distance_squared_to(_centroids[k])
			if d < best_d:
				best_d = d
				best_k = k
		_assign[i] = best_k


func _move_centroids_animated(smooth: bool) -> float:
	var old_cs: Array[Vector2] = _centroids.duplicate()
	var new_cs: Array[Vector2] = []
	var max_shift := 0.0
	for k in range(_centroids.size()):
		var sum_p := Vector2.ZERO
		var cnt := 0
		for i in range(_pts.size()):
			if _assign[i] == k:
				sum_p += _pts[i]
				cnt += 1
		var target := (sum_p / float(cnt)) if cnt > 0 else old_cs[k]
		max_shift = maxf(max_shift, target.distance_to(old_cs[k]))
		new_cs.append(target)

	if not smooth or max_shift < 0.002:
		for k in range(_centroids.size()):
			_centroids[k] = new_cs[k]
			(_centroid_trails[k] as Array).append(new_cs[k])
		_assign_points()
		return max_shift

	if _km_tween != null and _km_tween.is_valid():
		_km_tween.kill()
	_km_tween = create_tween()
	_km_tween.tween_method(func(t: float) -> void:
		for k in range(_centroids.size()):
			_centroids[k] = old_cs[k].lerp(new_cs[k], t)
		_assign_points()
		_update_kmeans_metrics()
		_canvas.queue_redraw()
	, 0.0, 1.0, 0.36).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_IN_OUT)
	_km_tween.finished.connect(func() -> void:
		for k in range(_centroids.size()):
			(_centroid_trails[k] as Array).append(new_cs[k])
		_canvas.queue_redraw()
	)
	return max_shift


func _compute_inertia() -> float:
	var sse := 0.0
	for i in range(_pts.size()):
		var k := int(_assign[i])
		if k >= 0 and k < _centroids.size():
			sse += _pts[i].distance_squared_to(_centroids[k])
	return sse


func _do_kmeans_step(smooth: bool) -> void:
	if _km_phase == 0:
		_assign_points()
		_km_phase = 1
		pulse_symbol("J", 0.65)
	else:
		var shift := _move_centroids_animated(smooth)
		_km_phase = 0
		_km_iter += 1
		pulse_symbol("mu", 0.7)
		if shift < 0.0025:
			_km_converged = true
			_stop_km_auto()
	_update_kmeans_metrics()
	_canvas.queue_redraw()


func _update_kmeans_metrics() -> void:
	var sse := _compute_inertia()
	var status_txt := "[color=%s]✓ 已收敛（质心不再移动）[/color]" % Palette.HEX_EMERALD if _km_converged else (
		"[color=%s]下一步：分配最近质心[/color]" % Palette.HEX_CYAN if _km_phase == 0 else "[color=%s]下一步：质心移向均值[/color]" % Palette.HEX_GOLD
	)
	_stats_rtl.text = (
		"[color=%s]聚类数 K:[/color] %d    [color=%s]迭代:[/color] %d\n" +
		"[color=%s]簇内平方和 J:[/color] %.3f\n%s"
	) % [
		Palette.HEX_CYAN, _k_count, Palette.HEX_TEXT, _km_iter,
		Palette.HEX_CORAL, sse,
		status_txt
	]
	emit_formula(
		"K-Means 聚类 · 交替优化",
		[
			{"key": "J", "text": "J", "color": Palette.HEX_CORAL},
			{"key": "", "text": " = Σ_k Σ_{x ∈ S_k} ‖x - ", "color": Palette.HEX_TEXT},
			{"key": "mu", "text": "μ_k", "color": Palette.HEX_GOLD},
			{"key": "", "text": "‖²   |   ", "color": Palette.HEX_TEXT},
			{"key": "mu", "text": "μ_k", "color": Palette.HEX_GOLD},
			{"key": "", "text": " ← (1/|S_k|) Σ x", "color": Palette.HEX_TEXT}
		],
		"[color=%s]K=%d[/color]  [color=%s]Iter=%d[/color]  [color=%s]J=%.3f[/color]" % [
			Palette.HEX_CYAN, _k_count, Palette.HEX_TEXT, _km_iter, Palette.HEX_CORAL, sse
		],
		"两步交替：先按最近质心划分 Voronoi 领地，再将质心滑向各自领地均值。",
		"无需人工标签，通过反复降低每个样本到所属簇中心的平方距离自动完成聚类。",
		"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [b]S_k[/b]：当前被分配给第 k 个质心的样本集合。\n• [color=#FBBF24][b]μ_k[/b][/color]：第 k 个簇的质心坐标。\n• [color=#FB7185][b]J[/b][/color]（簇内平方和 / Inertia）：所有点到所属质心距离平方总和，每步单调不增。"
	)


# --- PCA 2D -> 1D Logic ---
func _generate_pca_data(seed_val: int) -> void:
	_rng.seed = 606 + seed_val
	_pca_pts.clear()
	var true_ang := _rng.randf_range(0.35, 1.25)
	var u := Vector2(cos(true_ang), sin(true_ang))
	var v := Vector2(-u.y, u.x)
	var sum_p := Vector2.ZERO
	for _i in range(64):
		var s1 := clampf(_rng.randfn(0.0, 0.48), -0.95, 0.95)
		var s2 := clampf(_rng.randfn(0.0, 0.14), -0.45, 0.45)
		var p := u * s1 + v * s2
		_pca_pts.append(p)
		sum_p += p
	var m := sum_p / float(_pca_pts.size())
	for i in range(_pca_pts.size()):
		_pca_pts[i] -= m

	var cxx := 0.0
	var cyy := 0.0
	var cxy := 0.0
	var n := float(_pca_pts.size())
	for p in _pca_pts:
		cxx += p.x * p.x / n
		cyy += p.y * p.y / n
		cxy += p.x * p.y / n
	_pca_total_var = cxx + cyy
	_pca_opt_angle = 0.5 * atan2(2.0 * cxy, cxx - cyy)
	if _pca_opt_angle < 0.0:
		_pca_opt_angle += PI
	_pca_angle = fposmod(_pca_opt_angle + 1.05, PI)
	_angle_slider.set_value_no_signal(rad_to_deg(_pca_angle))


func _recompute_pca_metrics() -> void:
	_angle_lbl.text = "%d°" % int(round(rad_to_deg(_pca_angle)))
	var u := Vector2(cos(_pca_angle), sin(_pca_angle))
	var pvar := 0.0
	var rerr := 0.0
	var n := float(maxi(_pca_pts.size(), 1))
	for p in _pca_pts:
		var proj := p.dot(u)
		pvar += proj * proj / n
		rerr += (p - u * proj).length_squared() / n
	_pca_proj_var = pvar
	_pca_recon_err = rerr

	var ratio := (_pca_proj_var / maxf(_pca_total_var, 1e-6)) * 100.0
	_stats_rtl.text = (
		"[color=%s]总方差 Var_total:[/color] %.4f\n" +
		"[color=%s]1D 投影方差:[/color] %.4f (%.1f%%)\n" +
		"[color=%s]垂直重构误差:[/color] %.4f\n" +
		"[color=%s]最优 PC1 角度:[/color] %d°"
	) % [
		Palette.HEX_TEXT, _pca_total_var,
		Palette.HEX_CYAN, _pca_proj_var, ratio,
		Palette.HEX_CORAL, _pca_recon_err,
		Palette.HEX_GOLD, int(round(rad_to_deg(_pca_opt_angle)))
	]

	emit_formula(
		"主成分分析 · PCA (2D → 1D)",
		[
			{"key": "u", "text": "z = xᵀu   |   max_{‖u‖=1} uᵀΣu", "color": Palette.HEX_CYAN},
			{"key": "", "text": "  ⇔  ", "color": Palette.HEX_GOLD},
			{"key": "err", "text": "min Σ ‖x_i - z_i·u‖²", "color": Palette.HEX_CORAL}
		],
		"[color=%s]θ=%d°[/color]  [color=%s]Var(z)=%.4f (%.1f%%)[/color]  [color=%s]Err=%.4f[/color]  [color=%s]Sum=%.4f[/color]" % [
			Palette.HEX_GOLD, int(round(rad_to_deg(_pca_angle))),
			Palette.HEX_CYAN, _pca_proj_var, ratio, Palette.HEX_CORAL, _pca_recon_err,
			Palette.HEX_EMERALD, _pca_proj_var + _pca_recon_err
		],
		"把二维样本 x 压缩为一维新坐标 z = xᵀu：方差最大与重构误差最小在 PC1 上重合。",
		"找到协方差矩阵 Σ 的最大特征向量 u，保留最多信息完成线性降维。",
		"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]z = xᵀu[/b][/color]：降维后的 1D 标量输出（展示在画布下方一维数轴上）。\n• [b]Σ = (1/N) XᵀX[/b]：中心化数据的协方差矩阵。\n• [color=#38BDF8][b]uᵀΣu[/b][/color]：一维输出 z 的方差。\n• [color=#FB7185][b]‖x_i - z_i·u‖²[/b][/color]：丢掉垂直维度带来的重构误差。"
	)
	_canvas.queue_redraw()


func _animate_pca_to_pc1() -> void:
	_stop_pca_scan()
	var start_a := _pca_angle
	var target_a := _pca_opt_angle
	if absf(target_a - start_a) > PI * 0.5:
		target_a += PI if target_a < start_a else -PI
	if _pca_tween != null and _pca_tween.is_valid():
		_pca_tween.kill()
	_pca_tween = create_tween()
	_pca_tween.tween_method(func(a: float) -> void:
		_pca_angle = fposmod(a, PI)
		_angle_slider.set_value_no_signal(rad_to_deg(_pca_angle))
		_recompute_pca_metrics()
	, start_a, target_a, 0.72).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_IN_OUT)
	pulse_symbol("u", 0.9)


# --- PCA 3D -> 2D Logic ---
func _plane_basis_from_angles(pitch_r: float, yaw_r: float) -> Dictionary:
	# Normal vector from spherical angles (pitch, yaw)
	var n := Vector3(
		cos(pitch_r) * sin(yaw_r),
		sin(pitch_r),
		cos(pitch_r) * cos(yaw_r)
	).normalized()
	var ref := Vector3.UP if absf(n.y) < 0.92 else Vector3.RIGHT
	var u1 := ref.cross(n).normalized()
	var u2 := n.cross(u1).normalized()
	return {"u1": u1, "u2": u2, "n": n}


func _generate_pca3_data(seed_val: int) -> void:
	_rng.seed = 909 + seed_val
	_pts3.clear()
	_cols3.clear()

	# Random tilted optimal plane normal (so pancake sits clearly tilted in 3D space)
	_opt_pitch = _rng.randf_range(0.45, 1.05)
	_opt_yaw = _rng.randf_range(-1.2, 1.2)
	var basis := _plane_basis_from_angles(_opt_pitch, _opt_yaw)
	_opt_u1 = basis["u1"]
	_opt_u2 = basis["u2"]
	_opt_normal = basis["n"]

	# Generate two distinct clusters sitting inside the tilted pancake plane (with tiny thickness along normal)
	var sum_p := Vector3.ZERO
	for c_idx in range(2):
		var c_off := _opt_u1 * (-0.58 if c_idx == 0 else 0.58) + _opt_u2 * (-0.18 if c_idx == 0 else 0.18)
		var col := Palette.CYAN if c_idx == 0 else Palette.EMERALD
		for _i in range(34):
			var p := c_off + _opt_u1 * _rng.randfn(0.0, 0.34) + _opt_u2 * _rng.randfn(0.0, 0.42) + _opt_normal * _rng.randfn(0.0, 0.09)
			_pts3.append(p)
			_cols3.append(col)
			sum_p += p
	var m := sum_p / float(_pts3.size())
	_pca3_total_var = 0.0
	for i in range(_pts3.size()):
		_pts3[i] -= m
		_pca3_total_var += _pts3[i].length_squared() / float(_pts3.size())

	# Start projection plane intentionally misaligned (perpendicular-ish) so aligning to PC1-PC2 is dramatic!
	_plane_pitch = clampf(_opt_pitch - 0.95, -1.35, 1.35)
	_plane_yaw = wrapf(_opt_yaw + 1.25, -PI, PI)
	_pitch3_slider.set_value_no_signal(rad_to_deg(_plane_pitch))
	_yaw3_slider.set_value_no_signal(rad_to_deg(_plane_yaw))
	_pca3d_view.set_cloud(_pts3, _cols3)


func _recompute_pca3_metrics() -> void:
	_pitch3_lbl.text = "%d°" % int(round(rad_to_deg(_plane_pitch)))
	_yaw3_lbl.text = "%d°" % int(round(rad_to_deg(_plane_yaw)))

	var basis := _plane_basis_from_angles(_plane_pitch, _plane_yaw)
	var u1: Vector3 = basis["u1"]
	var u2: Vector3 = basis["u2"]

	var pvar := 0.0
	var rerr := 0.0
	var n := float(maxi(_pts3.size(), 1))
	for p in _pts3:
		var z1 := p.dot(u1)
		var z2 := p.dot(u2)
		pvar += (z1 * z1 + z2 * z2) / n
		var foot := u1 * z1 + u2 * z2
		rerr += (p - foot).length_squared() / n
	_pca3_proj_var = pvar
	_pca3_recon_err = rerr

	_pca3d_view.update_projection(_pts3, u1, u2)
	_pca3d_out_canvas.queue_redraw()

	var pct := (_pca3_proj_var / maxf(_pca3_total_var, 1e-6)) * 100.0
	_stats_rtl.text = (
		"[color=%s]3D 总方差 Var_total:[/color] %.4f\n" +
		"[color=%s]2D 主平面方差:[/color] %.4f (%.1f%%)\n" +
		"[color=%s]丢弃维度重构误差:[/color] %.4f\n" +
		"[color=%s]最优平面:[/color] φ=%d°, ψ=%d°"
	) % [
		Palette.HEX_TEXT, _pca3_total_var,
		Palette.HEX_CYAN, _pca3_proj_var, pct,
		Palette.HEX_CORAL, _pca3_recon_err,
		Palette.HEX_GOLD, int(round(rad_to_deg(_opt_pitch))), int(round(rad_to_deg(_opt_yaw)))
	]

	emit_formula(
		"三维主成分降维 · PCA (3D → 2D)",
		[
			{"key": "U", "text": "z = U₂ᵀx  (ℝ³→ℝ²)   |   max tr(U₂ᵀΣU₂)", "color": Palette.HEX_CYAN},
			{"key": "", "text": "  ⇔  ", "color": Palette.HEX_GOLD},
			{"key": "err", "text": "min Σ ‖x_i - U₂z_i‖²", "color": Palette.HEX_CORAL}
		],
		"[color=%s]φ=%d° ψ=%d°[/color]  [color=%s]Retained=%.1f%%[/color]  [color=%s]Var=%.3f[/color]  [color=%s]Err=%.3f[/color]" % [
			Palette.HEX_GOLD, int(round(rad_to_deg(_plane_pitch))), int(round(rad_to_deg(_plane_yaw))),
			Palette.HEX_EMERALD if pct > 90.0 else Palette.HEX_CYAN, pct,
			Palette.HEX_CYAN, _pca3_proj_var, Palette.HEX_CORAL, _pca3_recon_err
		],
		"把三维点云投影到最优二维主平面 U₂=[u₁, u₂]，丢弃噪声第 3 维却保留绝大部分信息！",
		"高维嵌入可视化（如单细胞 / 病理特征降到 2D 散点图）的线性基石。",
		"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]U₂ = [u₁, u₂] ∈ ℝ³ˣ²[/b][/color]：由两条正交单位基向量张成的金色 2D 投影平面。\n• [color=#38BDF8][b]z = U₂ᵀx = (xᵀu₁, xᵀu₂)[/b][/color]：降维后的二维坐标，实时绘制在右侧 2D 输出画布中。\n• [b]tr(U₂ᵀΣU₂)[/b]：二维平面保留的总方差（两根主轴方差之和）。\n• [color=#FB7185][b]‖x_i - U₂z_i‖²[/b][/color]：3D 图中珊瑚色垂线的长度平方——平面贴合数据薄饼时垂线趋近于 0！"
	)


func _animate_pca3_to_opt() -> void:
	_stop_pca3_scan()
	var sp := _plane_pitch
	var sy := _plane_yaw
	if _pca3_tween != null and _pca3_tween.is_valid():
		_pca3_tween.kill()
	_pca3_tween = create_tween()
	_pca3_tween.tween_method(func(t: float) -> void:
		_plane_pitch = lerpf(sp, _opt_pitch, t)
		_plane_yaw = lerpf(sy, _opt_yaw, t)
		_pitch3_slider.set_value_no_signal(rad_to_deg(_plane_pitch))
		_yaw3_slider.set_value_no_signal(rad_to_deg(_plane_yaw))
		_recompute_pca3_metrics()
	, 0.0, 1.0, 0.85).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_IN_OUT)
	pulse_symbol("U", 0.9)


func step_forward() -> void:
	if _mode == Mode.KMEANS:
		_do_kmeans_step(true)
	elif _mode == Mode.PCA_2D:
		_animate_pca_to_pc1()
	else:
		_animate_pca3_to_opt()


func reset_lab() -> void:
	if _mode == Mode.KMEANS:
		_load_kmeans_preset(_preset_idx)
	elif _mode == Mode.PCA_2D:
		_stop_pca_scan()
		_generate_pca_data(0)
		_recompute_pca_metrics()
	else:
		_stop_pca3_scan()
		_generate_pca3_data(0)
		_recompute_pca3_metrics()


func _process(delta: float) -> void:
	if _mode == Mode.KMEANS and _km_auto:
		_km_timer += delta
		if _km_timer >= 0.52:
			_km_timer = 0.0
			_do_kmeans_step(true)
	elif _mode == Mode.PCA_2D and _pca_scanning:
		var step_a := delta * 1.15
		_pca_angle = fposmod(_pca_angle + step_a, PI)
		_pca_scan_traveled += step_a
		_angle_slider.set_value_no_signal(rad_to_deg(_pca_angle))
		_recompute_pca_metrics()
		if _pca_scan_traveled >= PI * 1.05:
			_animate_pca_to_pc1()
	elif _mode == Mode.PCA_3D and _pca3_scanning:
		_pca3_scan_t += delta
		_plane_yaw = wrapf(_plane_yaw + delta * 1.15, -PI, PI)
		_plane_pitch = sin(_pca3_scan_t * 1.35) * 1.05
		_pitch3_slider.set_value_no_signal(rad_to_deg(_plane_pitch))
		_yaw3_slider.set_value_no_signal(rad_to_deg(_plane_yaw))
		_recompute_pca3_metrics()
		if _pca3_scan_t >= 3.2:
			_animate_pca3_to_opt()


func _on_3d_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_LEFT:
			_orbit3_dragging = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			_pca3d_view.zoom(-1.0)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			_pca3d_view.zoom(1.0)
	elif event is InputEventMouseMotion and _orbit3_dragging:
		var mm: InputEventMouseMotion = event
		_pca3d_view.orbit(mm.relative.x, mm.relative.y)


func _on_pca3d_out_draw() -> void:
	var sz := _pca3d_out_canvas.size
	if sz.x < 50.0 or sz.y < 50.0:
		return
	var pad := 30.0
	var side := minf(sz.x - pad * 2.0, sz.y - pad * 2.0 - 24.0)
	var origin := Vector2((sz.x - side) * 0.5, pad + 20.0 + (sz.y - pad * 2.0 - 24.0 - side) * 0.5)
	var rect := Rect2(origin, Vector2(side, side))

	var pct := (_pca3_proj_var / maxf(_pca3_total_var, 1e-6)) * 100.0
	Palette.draw_text(_pca3d_out_canvas, Palette.font_bold, Vector2(12, 22), "② 降维输出：2D 坐标 (z₁, z₂) · 保留 %.1f%%" % pct, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD if pct > 90.0 else Palette.CYAN)
	_pca3d_out_canvas.draw_rect(rect, Color(0.032, 0.045, 0.080, 1.0), true)
	_pca3d_out_canvas.draw_rect(rect, Palette.PANEL_BORDER, false, 1.4)

	var to_px := func(z1: float, z2: float) -> Vector2:
		return origin + Vector2((z1 + 1.6) / 3.2 * side, (1.0 - (z2 + 1.6) / 3.2) * side)

	# u1 (Gold) & u2 (Violet) axes inside 2D reduced output
	_pca3d_out_canvas.draw_line(to_px.call(-1.6, 0.0), to_px.call(1.6, 0.0), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.45), 1.4)
	_pca3d_out_canvas.draw_line(to_px.call(0.0, -1.6), to_px.call(0.0, 1.6), Color(Palette.VIOLET.r, Palette.VIOLET.g, Palette.VIOLET.b, 0.45), 1.4)
	Palette.draw_text(_pca3d_out_canvas, Palette.font_math, to_px.call(1.38, 0.08), "z₁", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)
	Palette.draw_text(_pca3d_out_canvas, Palette.font_math, to_px.call(0.08, 1.42), "z₂", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.VIOLET)

	var basis := _plane_basis_from_angles(_plane_pitch, _plane_yaw)
	var u1: Vector3 = basis["u1"]
	var u2: Vector3 = basis["u2"]
	for i in range(_pts3.size()):
		var p := _pts3[i]
		var px: Vector2 = to_px.call(clampf(p.dot(u1), -1.55, 1.55), clampf(p.dot(u2), -1.55, 1.55))
		Palette.draw_glow_dot(_pca3d_out_canvas, px, 4.4, _cols3[i], Color(1, 1, 1, 0.55))


func _get_2d_plot_rect() -> Rect2:
	var sz := _canvas.size
	if _mode == Mode.KMEANS:
		var pad := 34.0
		var side := minf(sz.x - pad * 2.0, sz.y - pad * 2.0 - 18.0)
		return Rect2(Vector2((sz.x - side) * 0.5, pad + 16.0 + (sz.y - pad * 2.0 - 18.0 - side) * 0.5), Vector2(side, side))
	else:
		var top_h := sz.y * 0.66 - 36.0
		var side := minf(sz.x - 64.0, maxf(top_h, 80.0))
		return Rect2(Vector2((sz.x - side) * 0.5, 34.0 + (top_h - side) * 0.5), Vector2(side, side))


func _math_to_px(p: Vector2) -> Vector2:
	var r := _get_2d_plot_rect()
	return r.position + Vector2((p.x + 1.15) / 2.30 * r.size.x, (1.0 - (p.y + 1.15) / 2.30) * r.size.y)


func _px_to_math(px: Vector2) -> Vector2:
	var r := _get_2d_plot_rect()
	var u := clampf((px.x - r.position.x) / maxf(r.size.x, 1.0), 0.0, 1.0)
	var v := clampf((px.y - r.position.y) / maxf(r.size.y, 1.0), 0.0, 1.0)
	return Vector2(lerpf(-1.15, 1.15, u), lerpf(1.15, -1.15, v))


func _on_canvas_input(event: InputEvent) -> void:
	if _mode == Mode.KMEANS:
		if event is InputEventMouseButton:
			var mb: InputEventMouseButton = event
			if mb.button_index == MOUSE_BUTTON_LEFT:
				if mb.pressed:
					_stop_km_auto()
					_km_converged = false
					_drag_centroid = -1
					for k in range(_centroids.size()):
						if _math_to_px(_centroids[k]).distance_to(mb.position) < 20.0:
							_drag_centroid = k
							break
					if _drag_centroid < 0 and _get_2d_plot_rect().has_point(mb.position):
						_pts.append(_px_to_math(mb.position))
						_assign_points()
						_update_kmeans_metrics()
						_canvas.queue_redraw()
				else:
					_drag_centroid = -1
		elif event is InputEventMouseMotion and _drag_centroid >= 0:
			_centroids[_drag_centroid] = _px_to_math((event as InputEventMouseMotion).position)
			_assign_points()
			_update_kmeans_metrics()
			_canvas.queue_redraw()
	elif _mode == Mode.PCA_2D:
		if event is InputEventMouseButton:
			var mb: InputEventMouseButton = event
			if mb.button_index == MOUSE_BUTTON_LEFT:
				if mb.pressed and _get_2d_plot_rect().has_point(mb.position):
					_stop_pca_scan()
					_dragging_axis = true
					_set_angle_from_mouse(mb.position)
				else:
					_dragging_axis = false
		elif event is InputEventMouseMotion and _dragging_axis:
			_set_angle_from_mouse((event as InputEventMouseMotion).position)


func _set_angle_from_mouse(pos: Vector2) -> void:
	var mp := _px_to_math(pos)
	if mp.length() > 0.05:
		_pca_angle = fposmod(atan2(mp.y, mp.x), PI)
		_angle_slider.set_value_no_signal(rad_to_deg(_pca_angle))
		_recompute_pca_metrics()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 60.0 or sz.y < 60.0:
		return
	var r2d := _get_2d_plot_rect()

	if _mode == Mode.KMEANS:
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(14, 22), "K-Means 聚类 · Voronoi 势力范围与质心自动迭代", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
		var cells := 36
		var cw := r2d.size.x / float(cells)
		for iy in range(cells):
			for ix in range(cells):
				var mp := Vector2(lerpf(-1.15, 1.15, (float(ix) + 0.5) / float(cells)), lerpf(1.15, -1.15, (float(iy) + 0.5) / float(cells)))
				var best_k := 0
				var best_d := 1e9
				for k in range(_centroids.size()):
					var d := mp.distance_squared_to(_centroids[k])
					if d < best_d:
						best_d = d
						best_k = k
				var cc: Color = CLUSTER_COLS[best_k % CLUSTER_COLS.size()]
				_canvas.draw_rect(Rect2(r2d.position.x + ix * cw, r2d.position.y + iy * cw, cw + 0.6, cw + 0.6), Color(cc.r, cc.g, cc.b, 0.11), true)

		_canvas.draw_rect(r2d, Palette.PANEL_BORDER, false, 1.4)

		for i in range(_pts.size()):
			var k := int(_assign[i])
			var col: Color = CLUSTER_COLS[k % CLUSTER_COLS.size()]
			var p_px := _math_to_px(_pts[i])
			var c_px := _math_to_px(_centroids[k])
			_canvas.draw_line(p_px, c_px, Color(col.r, col.g, col.b, 0.18), 1.0, true)
			Palette.draw_glow_dot(_canvas, p_px, 4.6, col, Color(1, 1, 1, 0.45))

		for k in range(_centroids.size()):
			var col: Color = CLUSTER_COLS[k % CLUSTER_COLS.size()]
			var tr: Array = _centroid_trails[k]
			if tr.size() >= 2:
				var tpts := PackedVector2Array()
				for tp in tr:
					tpts.append(_math_to_px(tp))
				tpts.append(_math_to_px(_centroids[k]))
				Palette.draw_glow_polyline(_canvas, tpts, Color(col.r, col.g, col.b, 0.8), 2.0, 0.25)
			var c_px := _math_to_px(_centroids[k])
			_canvas.draw_circle(c_px, 12.0, Color(0.04, 0.06, 0.12, 0.9))
			Palette.draw_glow_dot(_canvas, c_px, 8.8, col, Color.WHITE)
			Palette.draw_text(_canvas, Palette.font_math, c_px + Vector2(-7, 4), "μ%d" % (k + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(0.04, 0.06, 0.12, 1.0))
	elif _mode == Mode.PCA_2D:
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(14, 22), "① 原始 2D 空间 (x₁, x₂) · 拖动旋转投影轴 u", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)
		_canvas.draw_rect(r2d, Palette.PANEL_BORDER, false, 1.4)
		_canvas.draw_line(_math_to_px(Vector2(-1.15, 0.0)), _math_to_px(Vector2(1.15, 0.0)), Palette.GRID_DIM, 1.0)
		_canvas.draw_line(_math_to_px(Vector2(0.0, -1.15)), _math_to_px(Vector2(0.0, 1.15)), Palette.GRID_DIM, 1.0)

		var u := Vector2(cos(_pca_angle), sin(_pca_angle))
		var v := Vector2(-u.y, u.x)
		_canvas.draw_line(_math_to_px(-v * 1.1), _math_to_px(v * 1.1), Color(Palette.VIOLET.r, Palette.VIOLET.g, Palette.VIOLET.b, 0.32), 1.3, true)
		Palette.draw_glow_line(_canvas, _math_to_px(-u * 1.12), _math_to_px(u * 1.12), Palette.GOLD, 2.6, 0.30)

		var z_1d: Array[float] = []
		for p in _pca_pts:
			var proj := p.dot(u)
			z_1d.append(proj)
			var proj_p := u * proj
			var p_px := _math_to_px(p)
			var pr_px := _math_to_px(proj_p)
			_canvas.draw_line(p_px, pr_px, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.50), 1.2, true)
			_canvas.draw_circle(pr_px, 3.4, Palette.CYAN)
			_canvas.draw_circle(p_px, 4.0, Color(0.85, 0.92, 1.0, 0.85))

		var tip_px := _math_to_px(u * 0.96)
		Palette.draw_glow_dot(_canvas, tip_px, 7.0, Palette.GOLD, Color.WHITE)
		Palette.draw_text(_canvas, Palette.font_math, tip_px + Vector2(9, -4), "u (%d°)" % int(round(rad_to_deg(_pca_angle))), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

		var div_y := sz.y * 0.67
		_canvas.draw_line(Vector2(14, div_y), Vector2(sz.x - 14, div_y), Palette.PANEL_BORDER, 1.2)
		var pct := (_pca_proj_var / maxf(_pca_total_var, 1e-6)) * 100.0
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(14, div_y + 20), "② 降维输出：1D 新特征 z = xᵀu（2D → 1D · 保留信息 %.1f%%）" % pct, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

		var out_l := 44.0
		var out_r := sz.x - 44.0
		var out_w := maxf(out_r - out_l, 80.0)
		var axis_y := sz.y - 28.0
		var kde_h := maxf(axis_y - (div_y + 34.0), 32.0)

		var kde_pts := PackedVector2Array()
		var kde_poly := PackedVector2Array([Vector2(out_l, axis_y)])
		var bw := 0.12
		var max_d := 0.2
		var densities := PackedFloat64Array()
		densities.resize(80)
		for s in range(80):
			var zv := lerpf(-1.15, 1.15, float(s) / 79.0)
			var dsum := 0.0
			for zi in z_1d:
				var du := (zv - zi) / bw
				dsum += exp(-0.5 * du * du)
			densities[s] = dsum / (float(maxi(z_1d.size(), 1)) * bw * sqrt(TAU))
			max_d = maxf(max_d, densities[s])

		for s in range(80):
			var px := out_l + (float(s) / 79.0) * out_w
			var py := axis_y - (float(densities[s]) / max_d) * kde_h * 0.85
			kde_pts.append(Vector2(px, py))
			kde_poly.append(Vector2(px, py))
		kde_poly.append(Vector2(out_r, axis_y))

		_canvas.draw_colored_polygon(kde_poly, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.16))
		Palette.draw_glow_polyline(_canvas, kde_pts, Palette.CYAN, 2.2, 0.26)

		Palette.draw_glow_line(_canvas, Vector2(out_l, axis_y), Vector2(out_r, axis_y), Palette.GOLD, 2.0, 0.22)
		for tick: float in [-1.0, -0.5, 0.0, 0.5, 1.0]:
			var tx := out_l + ((tick + 1.15) / 2.30) * out_w
			_canvas.draw_line(Vector2(tx, axis_y - 4), Vector2(tx, axis_y + 4), Palette.TEXT_MUTED, 1.2)
			Palette.draw_text(_canvas, Palette.font_math, Vector2(tx - 10, axis_y + 16), "%.1f" % tick, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)

		for zi in z_1d:
			var px := out_l + ((clampf(zi, -1.15, 1.15) + 1.15) / 2.30) * out_w
			_canvas.draw_circle(Vector2(px, axis_y), 4.0, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.85))
			_canvas.draw_circle(Vector2(px, axis_y), 1.6, Color.WHITE)
