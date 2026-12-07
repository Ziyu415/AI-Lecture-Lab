extends LabBase
## Lab 1.2: Gradient Descent & 3D Loss Landscape SubViewport.
## Clean compact UI with '?' teaching badges (no parenthetical clutter).

var _vp_container: SubViewportContainer
var _viewport: SubViewport
var _surface_3d: LossSurface3D
var _sync_2d_canvas: Control
var _loss_chart_canvas: Control

var _surface_opt: OptionButton
var _optim_opt: OptionButton
var _lr_slider: HSlider
var _lr_lbl: Label
var _beta_slider: HSlider
var _beta_lbl: Label
var _w0_slider: HSlider
var _w0_lbl: Label
var _b0_slider: HSlider
var _b0_lbl: Label
var _play_btn: Button
var _stats_rtl: RichTextLabel

var _surface_mode: int = 0
var _optim_mode: int = 3

var _lr: float = 0.14
var _beta: float = 0.85
var _start_w: float = -1.85
var _start_b: float = 1.65

var _playing: bool = false
var _step_accum: float = 0.0
var _step_count: int = 0
var _orbit_dragging: bool = false

var _reg_pts: Array[Vector2] = [
	Vector2(-1.2, -0.82), Vector2(-0.85, -0.42), Vector2(-0.5, -0.10),
	Vector2(-0.15, 0.25), Vector2(0.25, 0.58), Vector2(0.65, 0.96),
	Vector2(1.05, 1.28), Vector2(1.35, 1.55)
]

var _opt_states: Dictionary = {}


func get_lab_id() -> String:
	return "lab_02"


func get_lab_title() -> String:
	return "1.2 梯度下降 · 3D 损失曲面与优化器竞速"


func _ready() -> void:
	_build_ui()
	_rebuild_landscape_and_reset()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: 3D Loss Surface SubViewport ---
	var vp_panel := PanelContainer.new()
	vp_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vp_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vp_panel.size_flags_stretch_ratio = 1.40
	vp_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.038, 0.052, 0.092, 1.0), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(vp_panel)

	var vp_wrapper := Control.new()
	vp_wrapper.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	vp_wrapper.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vp_panel.add_child(vp_wrapper)

	_vp_container = SubViewportContainer.new()
	_vp_container.set_anchors_preset(Control.PRESET_FULL_RECT)
	_vp_container.stretch = true
	_vp_container.mouse_filter = Control.MOUSE_FILTER_STOP
	_vp_container.gui_input.connect(_on_3d_input)
	vp_wrapper.add_child(_vp_container)

	_viewport = SubViewport.new()
	_viewport.own_world_3d = true
	_viewport.msaa_3d = Viewport.MSAA_4X
	_viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	_vp_container.add_child(_viewport)

	_surface_3d = LossSurface3D.new()
	_viewport.add_child(_surface_3d)

	var hud_lbl := RichTextLabel.new()
	hud_lbl.bbcode_enabled = true
	hud_lbl.fit_content = true
	hud_lbl.scroll_active = false
	hud_lbl.mouse_filter = Control.MOUSE_FILTER_IGNORE
	hud_lbl.position = Vector2(12, 8)
	hud_lbl.size = Vector2(440, 48)
	hud_lbl.add_theme_font_size_override("normal_font_size", 12)
	hud_lbl.text = (
		"[b][color=%s]3D 损失曲面 L(w, b)[/color][/b]  ·  左键拖拽旋转  |  滚轮缩放\n" +
		"[color=%s]● SGD[/color]   [color=%s]● Momentum[/color]   [color=%s]● Adam[/color]   [color=%s]→ -∇L[/color]"
	) % [Palette.HEX_TEXT, Palette.HEX_CYAN, Palette.HEX_GOLD, Palette.HEX_EMERALD, Palette.HEX_CORAL]
	vp_wrapper.add_child(hud_lbl)

	var cam_rst_btn := Button.new()
	cam_rst_btn.text = "重置视角"
	cam_rst_btn.anchor_left = 1.0
	cam_rst_btn.anchor_right = 1.0
	cam_rst_btn.offset_left = -92
	cam_rst_btn.offset_right = -8
	cam_rst_btn.offset_top = 8
	cam_rst_btn.offset_bottom = 36
	cam_rst_btn.focus_mode = Control.FOCUS_NONE
	cam_rst_btn.pressed.connect(func() -> void: _surface_3d.reset_camera())
	vp_wrapper.add_child(cam_rst_btn)

	# --- Middle Column: Synchronized 2D View + Live Loss Curve ---
	var mid_vb := VBoxContainer.new()
	mid_vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	mid_vb.size_flags_vertical = Control.SIZE_EXPAND_FILL
	mid_vb.size_flags_stretch_ratio = 0.78
	mid_vb.add_theme_constant_override("separation", 8)
	hbox.add_child(mid_vb)

	var sync_panel := PanelContainer.new()
	sync_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	sync_panel.size_flags_stretch_ratio = 1.25
	sync_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.050, 0.068, 0.115, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	mid_vb.add_child(sync_panel)

	_sync_2d_canvas = Control.new()
	_sync_2d_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_sync_2d_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_sync_2d_canvas.clip_contents = true
	_sync_2d_canvas.draw.connect(_on_sync_2d_draw)
	sync_panel.add_child(_sync_2d_canvas)

	var chart_panel := PanelContainer.new()
	chart_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	chart_panel.size_flags_stretch_ratio = 0.85
	chart_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.050, 0.068, 0.115, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	mid_vb.add_child(chart_panel)

	_loss_chart_canvas = Control.new()
	_loss_chart_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_loss_chart_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_loss_chart_canvas.clip_contents = true
	_loss_chart_canvas.draw.connect(_on_loss_chart_draw)
	chart_panel.add_child(_loss_chart_canvas)

	# --- Right Sidebar: Compact 276px ---
	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(276, 0)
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
		"损失地形", Palette.CYAN,
		"三种典型损失地形",
		"不同地形展示了凸优化、病态峡谷震荡以及非凸局部极小值等核心现象。",
		"[b][color=#38BDF8]① 线性回归真实碗[/color][/b]\n严格的凸函数，只有唯一的全局最低点，且与中间 2D 拟合直线实时联动。\n\n[b][color=#FBBF24]② 狭长峡谷[/color][/b]\n两个参数方向曲率相差 15 倍，模拟深度网络中最常见的病态地形——纯 SGD 会在陡壁来回锯齿震荡。\n\n[b][color=#FB7185]③ 非凸多峰[/color][/b]\n存在多个山谷（局部极小值）与鞍点，起点不同或是否带动量会决定最终落入哪个山谷。"
	))

	_surface_opt = Palette.make_option_button()
	_surface_opt.add_item("① 线性回归真实碗", 0)
	_surface_opt.add_item("② 狭长峡谷", 1)
	_surface_opt.add_item("③ 非凸多峰", 2)
	_surface_opt.select(0)
	_surface_opt.item_selected.connect(func(idx: int) -> void:
		_surface_mode = idx
		if idx == 1:
			_start_w = -2.05
			_start_b = 1.45
			_lr = 0.28
		elif idx == 2:
			_start_w = -1.70
			_start_b = 1.55
			_lr = 0.16
		else:
			_start_w = -1.85
			_start_b = 1.65
			_lr = 0.14
		_sync_sliders_from_state()
		_rebuild_landscape_and_reset()
	)
	svb.add_child(_surface_opt)

	svb.add_child(Palette.make_section_header(
		"优化算法", Palette.GOLD,
		"SGD vs Momentum vs Adam",
		"对比三代主流优化器在同样起点与学习率下的下降轨迹与收敛速度。",
		"• [color=#38BDF8][b]SGD[/b][/color]：θ ← θ - η∇L。完全依赖当前梯度，遇到陡峭峡谷容易来回震荡。\n• [color=#FBBF24][b]Momentum[/b][/color]：累积历史速度 vₜ = βvₜ₋₁ + ∇L。横壁震荡正负抵消，沿谷底加速前进。\n• [color=#34D399][b]Adam[/b][/color]：结合动量 m̂ 与梯度平方滑动均值 v̂，自动给每个参数分配合适的步长，是现代 Transformer/LLM 的标配优化器。"
	))

	_optim_opt = Palette.make_option_button()
	_optim_opt.add_item("SGD", 0)
	_optim_opt.add_item("Momentum", 1)
	_optim_opt.add_item("Adam", 2)
	_optim_opt.add_item("三者同场竞速", 3)
	_optim_opt.select(3)
	_optim_opt.item_selected.connect(func(idx: int) -> void:
		_optim_mode = idx
		_reset_optimizers()
	)
	svb.add_child(_optim_opt)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("超参数与起点", Palette.EMERALD))

	var lr_hdr := Palette.make_param_header(
		"学习率 η", Palette.GOLD,
		"学习率 η",
		"决定每一步沿负梯度方向迈多大步子——深度学习中最关键的超参数。",
		"[b][color=#FBBF24]学习率的三种表现[/color][/b]\n• [b]太小[/b]（如 0.02）：像蜗牛爬坡，迭代很久仍离谷底很远。\n• [b]适中[/b]（如 0.15）：稳步快速收敛。\n• [b]过大[/b]（如在峡谷中拉到 0.65）：一步跨过谷底撞上对面更高的山壁，Loss 反而剧烈震荡甚至发散！"
	)
	svb.add_child(lr_hdr["row"])
	_lr_lbl = lr_hdr["value_label"]

	_lr_slider = HSlider.new()
	_lr_slider.min_value = 0.01
	_lr_slider.max_value = 0.85
	_lr_slider.step = 0.01
	_lr_slider.value = _lr
	_lr_slider.value_changed.connect(func(v: float) -> void:
		_lr = v
		_lr_lbl.text = "%.2f" % v
		pulse_symbol("eta", 0.75)
		_update_stats_and_formula()
	)
	svb.add_child(_lr_slider)

	var beta_hdr := Palette.make_param_header(
		"动量系数 β", Palette.VIOLET,
		"动量衰减系数 β",
		"保留多少比例的历史速度（通常取 0.8~0.9），越大惯性越强。",
		"β = 0 时 Momentum 退化为普通 SGD；β 接近 0.9 时，小球具有很强的惯性，能冲过小坑与平坦鞍点，但过大也可能在谷底来回过冲。"
	)
	svb.add_child(beta_hdr["row"])
	_beta_lbl = beta_hdr["value_label"]

	_beta_slider = HSlider.new()
	_beta_slider.min_value = 0.0
	_beta_slider.max_value = 0.96
	_beta_slider.step = 0.02
	_beta_slider.value = _beta
	_beta_slider.value_changed.connect(func(v: float) -> void:
		_beta = v
		_beta_lbl.text = "%.2f" % v
		pulse_symbol("beta", 0.75)
		_update_stats_and_formula()
	)
	svb.add_child(_beta_slider)

	var w0_hdr := Palette.make_param_header("初始参数 w₀", Palette.CYAN)
	svb.add_child(w0_hdr["row"])
	_w0_lbl = w0_hdr["value_label"]

	_w0_slider = HSlider.new()
	_w0_slider.min_value = -2.2
	_w0_slider.max_value = 2.2
	_w0_slider.step = 0.05
	_w0_slider.value = _start_w
	_w0_slider.value_changed.connect(func(v: float) -> void:
		_start_w = v
		_w0_lbl.text = "%.2f" % v
		_reset_optimizers()
	)
	svb.add_child(_w0_slider)

	var b0_hdr := Palette.make_param_header("初始参数 b₀", Palette.VIOLET)
	svb.add_child(b0_hdr["row"])
	_b0_lbl = b0_hdr["value_label"]

	_b0_slider = HSlider.new()
	_b0_slider.min_value = -2.2
	_b0_slider.max_value = 2.2
	_b0_slider.step = 0.05
	_b0_slider.value = _start_b
	_b0_slider.value_changed.connect(func(v: float) -> void:
		_start_b = v
		_b0_lbl.text = "%.2f" % v
		_reset_optimizers()
	)
	svb.add_child(_b0_slider)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	svb.add_child(btn_row)

	_play_btn = Button.new()
	_play_btn.text = "▶ 自动下降"
	_play_btn.toggle_mode = true
	_play_btn.focus_mode = Control.FOCUS_NONE
	_play_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_play_btn.toggled.connect(func(v: bool) -> void:
		_playing = v
		_play_btn.text = "⏸ 暂停" if v else "▶ 自动下降"
	)
	btn_row.add_child(_play_btn)

	var step_btn := Button.new()
	step_btn.text = "单步"
	step_btn.focus_mode = Control.FOCUS_NONE
	step_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	step_btn.pressed.connect(step_forward)
	btn_row.add_child(step_btn)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("实时轨迹读数", Palette.CORAL))

	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_stats_rtl)

	_sync_sliders_from_state()


func _sync_sliders_from_state() -> void:
	_lr_slider.set_value_no_signal(_lr)
	_lr_lbl.text = "%.2f" % _lr
	_beta_slider.set_value_no_signal(_beta)
	_beta_lbl.text = "%.2f" % _beta
	_w0_slider.set_value_no_signal(_start_w)
	_w0_lbl.text = "%.2f" % _start_w
	_b0_slider.set_value_no_signal(_start_b)
	_b0_lbl.text = "%.2f" % _start_b


func eval_loss(w: float, b: float) -> float:
	if _surface_mode == 0:
		var s := 0.0
		for p in _reg_pts:
			var e := w * p.x + b - p.y
			s += e * e
		return s / float(_reg_pts.size())
	elif _surface_mode == 1:
		return 0.09 * w * w + 1.35 * b * b
	else:
		return 0.14 * (w * w + b * b) + 0.52 * sin(1.45 * w) * cos(1.35 * b) + 0.22 * cos(1.1 * w - 0.5) + 0.72


func eval_grad(w: float, b: float) -> Vector2:
	if _surface_mode == 0:
		var gw := 0.0
		var gb := 0.0
		var n := float(_reg_pts.size())
		for p in _reg_pts:
			var e := w * p.x + b - p.y
			gw += (2.0 / n) * e * p.x
			gb += (2.0 / n) * e
		return Vector2(gw, gb)
	elif _surface_mode == 1:
		return Vector2(0.18 * w, 2.70 * b)
	else:
		var gw := 0.28 * w + 0.52 * 1.45 * cos(1.45 * w) * cos(1.35 * b) - 0.22 * 1.1 * sin(1.1 * w - 0.5)
		var gb := 0.28 * b - 0.52 * 1.35 * sin(1.45 * w) * sin(1.35 * b)
		return Vector2(gw, gb)


func _rebuild_landscape_and_reset() -> void:
	_surface_3d.rebuild_surface(eval_loss)
	_reset_optimizers()


func _reset_optimizers() -> void:
	_playing = false
	if _play_btn != null:
		_play_btn.set_pressed_no_signal(false)
		_play_btn.text = "▶ 自动下降"
	_step_count = 0
	var p0 := Vector2(_start_w, _start_b)
	var l0 := eval_loss(p0.x, p0.y)
	_opt_states.clear()
	for k in ["sgd", "mom", "adam"]:
		_opt_states[k] = {
			"pos": p0,
			"vel": Vector2.ZERO,
			"m": Vector2.ZERO,
			"v": Vector2.ZERO,
			"trail": [p0],
			"losses": [l0]
		}
	_sync_visuals()


func reset_lab() -> void:
	_reset_optimizers()


func _is_opt_active(key: String) -> bool:
	if _optim_mode == 3:
		return true
	return (_optim_mode == 0 and key == "sgd") or (_optim_mode == 1 and key == "mom") or (_optim_mode == 2 and key == "adam")


func _get_primary_opt_key() -> String:
	if _optim_mode == 1:
		return "mom"
	if _optim_mode == 2:
		return "adam"
	return "sgd"


func step_forward() -> void:
	_step_count += 1
	var b1 := 0.9
	var b2 := 0.999
	var eps := 1e-8

	for k in ["sgd", "mom", "adam"]:
		if not _is_opt_active(k):
			continue
		var st: Dictionary = _opt_states[k]
		var pos: Vector2 = st["pos"]
		var g := eval_grad(pos.x, pos.y)

		if k == "sgd":
			pos = pos - _lr * g
		elif k == "mom":
			var vel: Vector2 = _beta * (st["vel"] as Vector2) + g
			st["vel"] = vel
			pos = pos - _lr * vel
		elif k == "adam":
			var m: Vector2 = b1 * (st["m"] as Vector2) + (1.0 - b1) * g
			var v: Vector2 = b2 * (st["v"] as Vector2) + (1.0 - b2) * Vector2(g.x * g.x, g.y * g.y)
			st["m"] = m
			st["v"] = v
			var m_hat := m / (1.0 - pow(b1, float(_step_count)))
			var v_hat := v / (1.0 - pow(b2, float(_step_count)))
			var step_vec := Vector2(m_hat.x / (sqrt(v_hat.x) + eps), m_hat.y / (sqrt(v_hat.y) + eps))
			pos = pos - (_lr * 0.55) * step_vec

		pos.x = clampf(pos.x, -3.5, 3.5)
		pos.y = clampf(pos.y, -3.5, 3.5)
		st["pos"] = pos
		var trail: Array = st["trail"]
		trail.append(pos)
		if trail.size() > 140:
			trail.remove_at(0)
		var losses: Array = st["losses"]
		losses.append(eval_loss(pos.x, pos.y))
		if losses.size() > 140:
			losses.remove_at(0)

	pulse_symbol("grad", 0.45)
	pulse_symbol("theta", 0.45)
	_sync_visuals()


func _process(delta: float) -> void:
	if not _playing:
		return
	_step_accum += delta
	if _step_accum >= 0.085:
		_step_accum = 0.0
		step_forward()
		if _step_count >= 120:
			_playing = false
			_play_btn.set_pressed_no_signal(false)
			_play_btn.text = "▶ 自动下降"


func _sync_visuals() -> void:
	for k in ["sgd", "mom", "adam"]:
		var st: Dictionary = _opt_states[k]
		_surface_3d.update_tracker(k, _is_opt_active(k), st["trail"], eval_loss)

	var pk := _get_primary_opt_key()
	var pst: Dictionary = _opt_states[pk]
	var ppos: Vector2 = pst["pos"]
	var pg := eval_grad(ppos.x, ppos.y)
	_surface_3d.update_gradient_arrow(ppos.x, ppos.y, pg, eval_loss)

	_update_stats_and_formula()
	_sync_2d_canvas.queue_redraw()
	_loss_chart_canvas.queue_redraw()


func _update_stats_and_formula() -> void:
	var lines := "[color=%s]迭代步数 t = %d[/color]\n" % [Palette.HEX_TEXT, _step_count]
	var meta := [
		["sgd", "SGD", Palette.HEX_CYAN],
		["mom", "Mom", Palette.HEX_GOLD],
		["adam", "Adam", Palette.HEX_EMERALD]
	]
	for item in meta:
		var k: String = item[0]
		if not _is_opt_active(k):
			continue
		var st: Dictionary = _opt_states[k]
		var p: Vector2 = st["pos"]
		var lv := eval_loss(p.x, p.y)
		lines += "[color=%s]%s[/color]: (%.2f, %.2f) L=%.3f\n" % [item[2], item[1], p.x, p.y, lv]
	_stats_rtl.text = lines

	var pk := _get_primary_opt_key()
	var ppos: Vector2 = (_opt_states[pk] as Dictionary)["pos"]
	var pg := eval_grad(ppos.x, ppos.y)

	if _optim_mode == 1:
		emit_formula(
			"动量梯度下降 · Momentum",
			[
				{"key": "vel", "text": "vₜ", "color": Palette.HEX_GOLD},
				{"key": "", "text": " = ", "color": Palette.HEX_TEXT},
				{"key": "beta", "text": "β", "color": Palette.HEX_VIOLET},
				{"key": "", "text": "vₜ₋₁ + ", "color": Palette.HEX_TEXT},
				{"key": "grad", "text": "∇L", "color": Palette.HEX_CORAL},
				{"key": "", "text": " ; ", "color": Palette.HEX_MUTED},
				{"key": "theta", "text": "θ", "color": Palette.HEX_CYAN},
				{"key": "", "text": " ← θ - ", "color": Palette.HEX_TEXT},
				{"key": "eta", "text": "η", "color": Palette.HEX_GOLD},
				{"key": "vel", "text": "vₜ", "color": Palette.HEX_GOLD}
			],
			"[color=%s]η=%.2f[/color]  [color=%s]β=%.2f[/color]  [color=%s]∇L=(%.2f, %.2f)[/color]" % [
				Palette.HEX_GOLD, _lr, Palette.HEX_VIOLET, _beta, Palette.HEX_CORAL, pg.x, pg.y
			],
			"动量抵消陡壁来回震荡，沿谷底方向持续加速。",
			"把过去每一步的梯度按衰减系数 β 累加成「速度 vₜ」，像重球滚下山坡一样带惯性前进。",
			"[b][color=#FBBF24]一、逐符号拆解[/color][/b]\n• [color=#FBBF24][b]vₜ[/b][/color]（当前速度/动量）：综合历史方向与当前坡度的累积梯度。\n• [color=#A78BFA][b]β[/b][/color]（动量系数，常取 0.8~0.9）：保留多少比例的旧速度，相当于“摩擦力的反面”。\n• [color=#FB7185][b]∇L[/b][/color]（当前梯度）：当前位置损失曲面上升最快的坡度向量。\n• [color=#38BDF8][b]θ[/b][/color]（参数向量 (w, b)）：沿速度反方向移动一步 η·vₜ。\n\n[b][color=#34D399]二、为什么能治好峡谷震荡？[/color][/b]\n在狭长峡谷里，垂直谷壁的梯度一会儿正一会儿负，叠加后互相抵消；沿着谷底的梯度方向始终一致，叠加后越来越快！"
		)
	elif _optim_mode == 2:
		emit_formula(
			"自适应优化器 · Adam",
			[
				{"key": "theta", "text": "θₜ₊₁", "color": Palette.HEX_EMERALD},
				{"key": "", "text": " = θₜ - ", "color": Palette.HEX_TEXT},
				{"key": "eta", "text": "η", "color": Palette.HEX_GOLD},
				{"key": "", "text": " · ", "color": Palette.HEX_TEXT},
				{"key": "grad", "text": "m̂ₜ / (√v̂ₜ + ε)", "color": Palette.HEX_CORAL}
			],
			"[color=%s]η=%.2f[/color]  [color=%s]θ=(%.2f, %.2f)[/color]  [color=%s]∇L=(%.2f, %.2f)[/color]" % [
				Palette.HEX_GOLD, _lr, Palette.HEX_EMERALD, ppos.x, ppos.y, Palette.HEX_CORAL, pg.x, pg.y
			],
			"Adam 为每个参数自适应缩放步长：陡坡缩步、缓坡加速。",
			"融合「动量 m̂ₜ」与「梯度幅值归一化 √v̂ₜ」，让每个坐标轴都拥有独立自适应的有效学习率。",
			"[b][color=#34D399]一、逐符号拆解[/color][/b]\n• [color=#FB7185][b]m̂ₜ[/b][/color]（一阶矩估计）：梯度的指数滑动平均（含偏差修正），提供类似 Momentum 的方向惯性。\n• [color=#FB7185][b]v̂ₜ[/b][/color]（二阶矩估计）：梯度[b]平方[/b]的指数滑动平均，衡量该方向坡度有多剧烈。\n• [color=#FBBF24][b]η / (√v̂ₜ + ε)[/b][/color]：有效学习率——陡峭方向 √v̂ₜ 很大，步长自动缩小防飞出；平坦方向 √v̂ₜ 很小，步长自动放大提速。\n• [b]ε[/b]（极小常数 10⁻⁸）：防止除以 0。\n\n[b][color=#38BDF8]二、工程地位[/color][/b]\n几乎所有现代大模型（GPT、Llama、Diffusion）都使用 Adam 或其权重衰减变体 AdamW。"
		)
	else:
		emit_formula(
			"梯度下降更新律 · Gradient Descent",
			[
				{"key": "theta", "text": "θₜ₊₁", "color": Palette.HEX_CYAN},
				{"key": "", "text": " = ", "color": Palette.HEX_TEXT},
				{"key": "theta", "text": "θₜ", "color": Palette.HEX_CYAN},
				{"key": "", "text": " - ", "color": Palette.HEX_TEXT},
				{"key": "eta", "text": "η", "color": Palette.HEX_GOLD},
				{"key": "", "text": " · ", "color": Palette.HEX_TEXT},
				{"key": "grad", "text": "∇L(θₜ)", "color": Palette.HEX_CORAL}
			],
			"[color=%s]θ=(%.2f, %.2f)[/color]  [color=%s]η=%.2f[/color]  [color=%s]∇L=(%.2f, %.2f)[/color]  [color=%s]L=%.4f[/color]" % [
				Palette.HEX_CYAN, ppos.x, ppos.y, Palette.HEX_GOLD, _lr, Palette.HEX_CORAL, pg.x, pg.y,
				Palette.HEX_EMERALD, eval_loss(ppos.x, ppos.y)
			],
			"负梯度 -∇L 指向局部最陡下坡方向，学习率 η 控制步幅大小。",
			"整个深度学习最核心的一行更新式：沿着损失下降最快的反坡度方向挪动参数。",
			"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]θₜ / θₜ₊₁[/b][/color]：第 t 步与更新后的参数向量（本实验中即 (w, b)）。\n• [color=#FB7185][b]∇L(θₜ)[/b][/color]（梯度）：由偏导组成的向量 (∂L/∂w, ∂L/∂b)，指向函数值[b]上升最快[/b]的方向；因此前面带[b]负号[/b]表示下坡。\n• [color=#FBBF24][b]η[/b][/color]（学习率）：步长缩放系数，决定每次沿下坡迈多远。\n\n[b][color=#34D399]二、直觉记忆[/color][/b]\n坡越陡（|∇L| 越大），迈步越大；快到谷底时坡度趋近 0，脚步自然放慢并停在最低点。"
		)


func _on_3d_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_LEFT:
			_orbit_dragging = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			_surface_3d.zoom(-1.0)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			_surface_3d.zoom(1.0)
	elif event is InputEventMouseMotion and _orbit_dragging:
		var mm: InputEventMouseMotion = event
		_surface_3d.orbit(mm.relative.x, mm.relative.y)


func _on_sync_2d_draw() -> void:
	var sz := _sync_2d_canvas.size
	if sz.x < 30.0 or sz.y < 30.0:
		return
	var pad := 30.0
	var w := sz.x - pad * 2.0
	var h := sz.y - pad * 2.0

	if _surface_mode == 0:
		Palette.draw_text(_sync_2d_canvas, Palette.font_bold, Vector2(10, 18), "同步 2D 拟合直线  ŷ = wx + b", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)
		var to_px := func(p: Vector2) -> Vector2:
			return Vector2(pad + (p.x + 1.6) / 3.2 * w, pad + (1.0 - (p.y + 1.6) / 3.8) * h)

		_sync_2d_canvas.draw_line(to_px.call(Vector2(-1.6, 0.0)), to_px.call(Vector2(1.6, 0.0)), Palette.AXIS_COLOR, 1.2, true)
		_sync_2d_canvas.draw_line(to_px.call(Vector2(0.0, -1.6)), to_px.call(Vector2(0.0, 2.2)), Palette.AXIS_COLOR, 1.2, true)

		var col_map := {"sgd": Palette.CYAN, "mom": Palette.GOLD, "adam": Palette.EMERALD}
		for k in ["sgd", "mom", "adam"]:
			if not _is_opt_active(k):
				continue
			var pos: Vector2 = (_opt_states[k] as Dictionary)["pos"]
			Palette.draw_glow_line(_sync_2d_canvas, to_px.call(Vector2(-1.55, pos.x * -1.55 + pos.y)), to_px.call(Vector2(1.55, pos.x * 1.55 + pos.y)), col_map[k], 2.4, 0.25)

		for pt in _reg_pts:
			Palette.draw_glow_dot(_sync_2d_canvas, to_px.call(pt), 4.8, Palette.SKY_LIGHT, Color.WHITE)
	else:
		Palette.draw_text(_sync_2d_canvas, Palette.font_bold, Vector2(10, 18), "俯视等高线轨迹 (w, b)", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)
		var to_px := func(p: Vector2) -> Vector2:
			var u := (clampf(p.x, -LossSurface3D.RANGE, LossSurface3D.RANGE) + LossSurface3D.RANGE) / (2.0 * LossSurface3D.RANGE)
			var v := 1.0 - (clampf(p.y, -LossSurface3D.RANGE, LossSurface3D.RANGE) + LossSurface3D.RANGE) / (2.0 * LossSurface3D.RANGE)
			return Vector2(pad + u * w, pad + v * h)

		var cells := 20
		var cw := w / float(cells)
		var ch := h / float(cells)
		for iy in range(cells):
			for ix in range(cells):
				var mw := lerpf(-LossSurface3D.RANGE, LossSurface3D.RANGE, (float(ix) + 0.5) / float(cells))
				var mb := lerpf(LossSurface3D.RANGE, -LossSurface3D.RANGE, (float(iy) + 0.5) / float(cells))
				var lv := clampf(eval_loss(mw, mb) / 3.0, 0.0, 1.0)
				var c := Color.from_hsv(lerpf(0.54, 0.94, lv), 0.55, lerpf(0.11, 0.28, lv), 0.85)
				_sync_2d_canvas.draw_rect(Rect2(pad + ix * cw, pad + iy * ch, cw + 0.6, ch + 0.6), c, true)

		_sync_2d_canvas.draw_line(to_px.call(Vector2(-2.4, 0.0)), to_px.call(Vector2(2.4, 0.0)), Palette.AXIS_COLOR, 1.0, true)
		_sync_2d_canvas.draw_line(to_px.call(Vector2(0.0, -2.4)), to_px.call(Vector2(0.0, 2.4)), Palette.AXIS_COLOR, 1.0, true)

		var col_map := {"sgd": LossSurface3D.NEON_SGD, "mom": LossSurface3D.NEON_MOM, "adam": LossSurface3D.NEON_ADAM}
		for k in ["sgd", "mom", "adam"]:
			if not _is_opt_active(k):
				continue
			var trail: Array = (_opt_states[k] as Dictionary)["trail"]
			var pts := PackedVector2Array()
			for tp in trail:
				pts.append(to_px.call(tp))
			Palette.draw_glow_polyline(_sync_2d_canvas, pts, col_map[k], 2.5, 0.34)
			if not pts.is_empty():
				Palette.draw_glow_dot(_sync_2d_canvas, pts[pts.size() - 1], 5.2, col_map[k], Color.WHITE)


func _on_loss_chart_draw() -> void:
	var sz := _loss_chart_canvas.size
	if sz.x < 30.0 or sz.y < 30.0:
		return
	var pad_l := 34.0
	var pad_r := 12.0
	var pad_t := 26.0
	var pad_b := 18.0
	var w := sz.x - pad_l - pad_r
	var h := sz.y - pad_t - pad_b

	Palette.draw_text(_loss_chart_canvas, Palette.font_bold, Vector2(10, 18), "Loss 下降曲线  L(t)", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)

	var max_l := 0.5
	var max_len := 10
	for k in ["sgd", "mom", "adam"]:
		if not _is_opt_active(k):
			continue
		var ls: Array = (_opt_states[k] as Dictionary)["losses"]
		if ls.size() > max_len:
			max_len = ls.size()
		for val in ls:
			max_l = maxf(max_l, minf(float(val), 8.0))

	_loss_chart_canvas.draw_line(Vector2(pad_l, pad_t), Vector2(pad_l, pad_t + h), Palette.AXIS_COLOR, 1.2)
	_loss_chart_canvas.draw_line(Vector2(pad_l, pad_t + h), Vector2(pad_l + w, pad_t + h), Palette.AXIS_COLOR, 1.2)
	Palette.draw_text(_loss_chart_canvas, Palette.font_math, Vector2(4, pad_t + 9), "%.1f" % max_l, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)
	Palette.draw_text(_loss_chart_canvas, Palette.font_math, Vector2(14, pad_t + h), "0", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)

	var col_map := {"sgd": Palette.CYAN, "mom": Palette.GOLD, "adam": Palette.EMERALD}
	for k in ["sgd", "mom", "adam"]:
		if not _is_opt_active(k):
			continue
		var ls: Array = (_opt_states[k] as Dictionary)["losses"]
		if ls.size() < 2:
			continue
		var poly := PackedVector2Array()
		for i in range(ls.size()):
			var x := pad_l + (float(i) / float(maxi(max_len - 1, 1))) * w
			var y := pad_t + (1.0 - clampf(float(ls[i]) / max_l, 0.0, 1.0)) * h
			poly.append(Vector2(x, y))
		Palette.draw_glow_polyline(_loss_chart_canvas, poly, col_map[k], 2.0, 0.24)
