extends LabBase
## Lab 1.4: Neural Network Forward Pass, Backpropagation & Chain-Rule Microscope.
## Full 4-stage animated loop during Auto-Learning (Forward -> Loss -> Backward -> Update),
## configurable animation speed, clickable edge chain-rule inspector, and toggleable
## quantitative metrics panel (Loss, y_hat vs y, Gradient Norm ||dL/dw||).

enum Phase { IDLE, FORWARD, LOSS, BACKWARD, UPDATE }

const LAYER_SIZES: Array[int] = [2, 3, 2, 1]

var _canvas: Control
var _metrics_panel: PanelContainer
var _metrics_canvas: Control

var _x1_slider: HSlider
var _x1_lbl: Label
var _x2_slider: HSlider
var _x2_lbl: Label
var _target_opt: OptionButton
var _lr_slider: HSlider
var _lr_lbl: Label
var _speed_slider: HSlider
var _speed_lbl: Label
var _auto_btn: Button
var _phase_lbl: Label
var _inspector_rtl: RichTextLabel
var _loss_rtl: RichTextLabel

var _chk_show_metrics: CheckButton
var _chk_loss_curve: CheckBox
var _chk_pred_curve: CheckBox
var _chk_grad_curve: CheckBox

var _show_metrics: bool = true
var _show_loss_curve: bool = true
var _show_pred_curve: bool = true
var _show_grad_curve: bool = false

# Network parameters
var _weights: Array = []
var _biases: Array = []
var _z_vals: Array = []
var _a_vals: Array = []
var _deltas: Array = []
var _grad_w: Array = []
var _grad_b: Array = []

# Inputs & training state
var _x_in: Vector2 = Vector2(0.85, -0.45)
var _y_target: float = 1.0
var _lr: float = 0.55
var _anim_speed: float = 1.4
var _step_num: int = 0

var _loss_history: Array[float] = []
var _pred_history: Array[float] = []
var _grad_history: Array[float] = []

# Phase & animated loop state
var _phase: int = Phase.IDLE
var _pulse_progress: float = 0.0
var _pulse_dir: int = 0
var _phase_hold: float = 0.0
var _update_flash: float = 0.0
var _auto_train: bool = false

# Selection / hover for chain-rule inspector
var _sel_layer: int = 2
var _sel_from: int = 0
var _sel_to: int = 0
var _hover_edge: Dictionary = {}

var _node_positions: Array = []
var _rng := RandomNumberGenerator.new()


func get_lab_id() -> String:
	return "lab_04"


func get_lab_title() -> String:
	return "1.4 神经网络与反向传播"


func _ready() -> void:
	_build_ui()
	_init_network(77)
	_run_forward()
	_run_backward()
	_record_metrics_point()
	_trigger_phase(Phase.FORWARD)


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left Column: Network Graph + Toggleable Quantitative Metrics Panel ---
	var left_vb := VBoxContainer.new()
	left_vb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left_vb.size_flags_vertical = Control.SIZE_EXPAND_FILL
	left_vb.add_theme_constant_override("separation", 8)
	hbox.add_child(left_vb)

	var net_panel := PanelContainer.new()
	net_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	net_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	net_panel.size_flags_stretch_ratio = 1.65
	net_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	left_vb.add_child(net_panel)

	var net_wrap := Control.new()
	net_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	net_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	net_panel.add_child(net_wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.mouse_filter = Control.MOUSE_FILTER_STOP
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	net_wrap.add_child(_canvas)

	var net_help := HelpBadge.new(
		"网络图与连边颜色含义",
		"线条青色为正权重、珊瑚红为负权重，粗细代表 |w|；点击任意连边拆解偏导。",
		"[b][color=#38BDF8]看懂这张神经网络图[/color][/b]\n• [b]节点圆圈[/b]：内部数字为当前激活值 a = σ(z)，发光亮度越强代表激活越强。\n• [b]连边颜色[/b]：[color=#38BDF8]青色[/color]代表正权重 w > 0，[color=#FB7185]珊瑚红[/color]代表负权重 w < 0，线越粗代表绝对值越大。\n• [b]流动光点[/b]：[color=#38BDF8]青色光点[/color]向右代表前向计算；[color=#FBBF24]金色光点[/color]向左代表反向传播梯度；更新瞬间闪现[color=#34D399]翠绿光晕[/color]。\n\n点击图中任意一条连边，右侧「链式法则显微镜」会立即显示该权重的完整偏导计算过程！"
	)
	net_help.anchor_left = 1.0
	net_help.anchor_right = 1.0
	net_help.offset_left = -28
	net_help.offset_right = -6
	net_help.offset_top = 6
	net_help.offset_bottom = 28
	net_wrap.add_child(net_help)

	# Quantitative Metrics Panel (Toggleable!)
	_metrics_panel = PanelContainer.new()
	_metrics_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_metrics_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_metrics_panel.size_flags_stretch_ratio = 0.72
	_metrics_panel.custom_minimum_size = Vector2(0, 138)
	_metrics_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.045, 0.064, 0.108, 0.94), Palette.PANEL_BORDER, 10, 1
	))
	left_vb.add_child(_metrics_panel)

	var m_vb := VBoxContainer.new()
	m_vb.add_theme_constant_override("separation", 4)
	_metrics_panel.add_child(m_vb)

	var m_hdr := HBoxContainer.new()
	m_hdr.add_theme_constant_override("separation", 10)
	m_vb.add_child(m_hdr)

	var m_title := Palette.make_section_label("量化指标曲线", Palette.CORAL)
	m_hdr.add_child(m_title)
	m_hdr.add_child(HelpBadge.new(
		"训练过程量化指标",
		"可自由勾选对比 Loss、预测值 ŷ 与梯度范数 ‖∇w‖₂ 随迭代的变化趋势。",
		"• [color=#FB7185][b]Loss 曲线[/b][/color]：L = ½(ŷ - y)²，理想训练应单调平滑趋近于 0。\n• [color=#38BDF8][b]预测值 ŷ[/b][/color]：观察网络输出如何一步步逼近绿色虚线目标 y。\n• [color=#FBBF24][b]梯度范数 ‖∇w‖₂[/b][/color]：衡量全网参数更新的“推动力”大小——接近收敛时梯度自然减小；若早期就过小，则说明可能出现梯度消失。"
	))

	_chk_loss_curve = CheckBox.new()
	_chk_loss_curve.text = "Loss"
	_chk_loss_curve.button_pressed = true
	_chk_loss_curve.focus_mode = Control.FOCUS_NONE
	_chk_loss_curve.add_theme_color_override("font_color", Palette.CORAL)
	_chk_loss_curve.toggled.connect(func(v: bool) -> void:
		_show_loss_curve = v
		_metrics_canvas.queue_redraw()
	)
	m_hdr.add_child(_chk_loss_curve)

	_chk_pred_curve = CheckBox.new()
	_chk_pred_curve.text = "预测 ŷ"
	_chk_pred_curve.button_pressed = true
	_chk_pred_curve.focus_mode = Control.FOCUS_NONE
	_chk_pred_curve.add_theme_color_override("font_color", Palette.CYAN)
	_chk_pred_curve.toggled.connect(func(v: bool) -> void:
		_show_pred_curve = v
		_metrics_canvas.queue_redraw()
	)
	m_hdr.add_child(_chk_pred_curve)

	_chk_grad_curve = CheckBox.new()
	_chk_grad_curve.text = "梯度范数 ‖∇w‖"
	_chk_grad_curve.button_pressed = false
	_chk_grad_curve.focus_mode = Control.FOCUS_NONE
	_chk_grad_curve.add_theme_color_override("font_color", Palette.GOLD)
	_chk_grad_curve.toggled.connect(func(v: bool) -> void:
		_show_grad_curve = v
		_metrics_canvas.queue_redraw()
	)
	m_hdr.add_child(_chk_grad_curve)

	_metrics_canvas = Control.new()
	_metrics_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_metrics_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_metrics_canvas.clip_contents = true
	_metrics_canvas.draw.connect(_on_metrics_canvas_draw)
	m_vb.add_child(_metrics_canvas)

	# --- Right Sidebar: Compact 286px ---
	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(286, 0)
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
	svb.add_theme_constant_override("separation", 7)
	scroll.add_child(svb)

	svb.add_child(Palette.make_section_header(
		"四阶段训练推演", Palette.GOLD,
		"训练循环的四拍节奏",
		"神经网络每学一步都严格经历：前向传播 → 计算误差 → 反向传播 → 权重更新。",
		"[b][color=#38BDF8]① 前向传播[/color][/b]：输入乘权重加偏置过激活，逐层算出预测 ŷ。\n[b][color=#FB7185]② 计算误差[/color][/b]：比较 ŷ 与真实标签 y，算出损失 L。\n[b][color=#FBBF24]③ 反向传播[/color][/b]：用链式法则把误差从输出层反推回每一根权重，算出 ∂L/∂w。\n[b][color=#34D399]④ 更新权重[/color][/b]：所有权重按 w ← w - η·∂L/∂w 同步修正。\n\n开启「自动学习」后，动画会完整循环演绎这四个阶段！"
	))

	_phase_lbl = Label.new()
	_phase_lbl.add_theme_font_override("font", Palette.font_bold)
	_phase_lbl.add_theme_font_size_override("font_size", 13)
	_phase_lbl.add_theme_color_override("font_color", Palette.CYAN)
	svb.add_child(_phase_lbl)

	var p_grid := GridContainer.new()
	p_grid.columns = 2
	p_grid.add_theme_constant_override("h_separation", 6)
	p_grid.add_theme_constant_override("v_separation", 6)
	svb.add_child(p_grid)

	var b_fwd := Button.new()
	b_fwd.text = "① 前向传播"
	b_fwd.focus_mode = Control.FOCUS_NONE
	b_fwd.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_fwd.pressed.connect(func() -> void: _stop_auto(); _trigger_phase(Phase.FORWARD))
	p_grid.add_child(b_fwd)

	var b_loss := Button.new()
	b_loss.text = "② 计算误差"
	b_loss.focus_mode = Control.FOCUS_NONE
	b_loss.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_loss.pressed.connect(func() -> void: _stop_auto(); _trigger_phase(Phase.LOSS))
	p_grid.add_child(b_loss)

	var b_bwd := Button.new()
	b_bwd.text = "③ 反向传播"
	b_bwd.focus_mode = Control.FOCUS_NONE
	b_bwd.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_bwd.pressed.connect(func() -> void: _stop_auto(); _trigger_phase(Phase.BACKWARD))
	p_grid.add_child(b_bwd)

	var b_upd := Button.new()
	b_upd.text = "④ 更新权重"
	b_upd.focus_mode = Control.FOCUS_NONE
	b_upd.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_upd.pressed.connect(func() -> void: _stop_auto(); _trigger_phase(Phase.UPDATE))
	p_grid.add_child(b_upd)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动学习循环"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_train = v
		_auto_btn.text = "⏸ 暂停自动学习" if v else "▶ 自动学习循环"
		if v:
			_trigger_phase(Phase.FORWARD)
	)
	svb.add_child(_auto_btn)

	# Animation speed slider
	var spd_hdr := Palette.make_param_header("动画倍速", Palette.GOLD)
	svb.add_child(spd_hdr["row"])
	_speed_lbl = spd_hdr["value_label"]
	_speed_lbl.text = "%.1f×" % _anim_speed

	_speed_slider = HSlider.new()
	_speed_slider.min_value = 0.5
	_speed_slider.max_value = 4.0
	_speed_slider.step = 0.1
	_speed_slider.value = _anim_speed
	_speed_slider.value_changed.connect(func(v: float) -> void:
		_anim_speed = v
		_speed_lbl.text = "%.1f×" % v
	)
	svb.add_child(_speed_slider)

	var t_met := Palette.make_toggle_with_help(
		"显示量化指标曲线", true,
		"量化指标开关",
		"在网络图下方展开/收起 Loss、预测值 ŷ 与梯度范数曲线面板。",
		"课堂讲解初期可先收起曲线专注看光脉冲；进入多轮迭代演示时再打开曲线，直观展示误差如何随每轮循环稳步归零。"
	)
	_chk_show_metrics = t_met["check"]
	_chk_show_metrics.toggled.connect(func(v: bool) -> void:
		_show_metrics = v
		_metrics_panel.visible = v
	)
	svb.add_child(t_met["row"])

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("输入样本与学习率", Palette.CYAN))

	var r1 := Palette.make_param_header("输入 x₁", Palette.CYAN)
	svb.add_child(r1["row"])
	_x1_lbl = r1["value_label"]
	_x1_slider = HSlider.new()
	_x1_slider.min_value = -1.5
	_x1_slider.max_value = 1.5
	_x1_slider.step = 0.05
	_x1_slider.value = _x_in.x
	_x1_slider.value_changed.connect(func(v: float) -> void:
		_x_in.x = v
		_x1_lbl.text = "%.2f" % v
		_run_forward()
		_run_backward()
		_update_ui_text()
		_canvas.queue_redraw()
	)
	svb.add_child(_x1_slider)

	var r2 := Palette.make_param_header("输入 x₂", Palette.CYAN)
	svb.add_child(r2["row"])
	_x2_lbl = r2["value_label"]
	_x2_slider = HSlider.new()
	_x2_slider.min_value = -1.5
	_x2_slider.max_value = 1.5
	_x2_slider.step = 0.05
	_x2_slider.value = _x_in.y
	_x2_slider.value_changed.connect(func(v: float) -> void:
		_x_in.y = v
		_x2_lbl.text = "%.2f" % v
		_run_forward()
		_run_backward()
		_update_ui_text()
		_canvas.queue_redraw()
	)
	svb.add_child(_x2_slider)

	var r3 := HBoxContainer.new()
	r3.add_theme_constant_override("separation", 6)
	svb.add_child(r3)
	var lt := Label.new()
	lt.text = "目标标签 y"
	lt.add_theme_font_size_override("font_size", 13)
	r3.add_child(lt)
	_target_opt = Palette.make_option_button()
	_target_opt.add_item("y = 1.0", 1)
	_target_opt.add_item("y = 0.0", 0)
	_target_opt.select(0)
	_target_opt.item_selected.connect(func(idx: int) -> void:
		_y_target = 1.0 if idx == 0 else 0.0
		_run_forward()
		_run_backward()
		_update_ui_text()
		_canvas.queue_redraw()
		_metrics_canvas.queue_redraw()
	)
	r3.add_child(_target_opt)

	var r4 := Palette.make_param_header("学习率 η", Palette.GOLD)
	svb.add_child(r4["row"])
	_lr_lbl = r4["value_label"]
	_lr_slider = HSlider.new()
	_lr_slider.min_value = 0.05
	_lr_slider.max_value = 1.5
	_lr_slider.step = 0.05
	_lr_slider.value = _lr
	_lr_slider.value_changed.connect(func(v: float) -> void:
		_lr = v
		_lr_lbl.text = "%.2f" % v
		_update_ui_text()
	)
	svb.add_child(_lr_slider)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_header(
		"链式法则显微镜", Palette.VIOLET,
		"链式法则如何计算 ∂L/∂w",
		"点击左侧任意连边，把该权重的梯度精确拆成三项乘积。",
		"[b][color=#A78BFA]反向传播的核心恒等式[/color][/b]\n∂L/∂w = [color=#FB7185](∂L/∂a)[/color] × [color=#A78BFA]σ'(z)[/color] × [color=#38BDF8]a_prev[/color]\n\n• [color=#FB7185]∂L/∂a[/color]：后层传回来的误差责任。\n• [color=#A78BFA]σ'(z)[/color]：当前神经元激活函数的局部斜率。\n• [color=#38BDF8]a_prev[/color]：这条连边上游输入的激活强度（上游没激活，这条边就没责任）。\n\n三者相乘，就得到这根权重该往哪调、调多少！"
	))

	var insp_card := PanelContainer.new()
	insp_card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.055, 0.075, 0.125, 0.96), Color(Palette.VIOLET.r, Palette.VIOLET.g, Palette.VIOLET.b, 0.65), 8, 1
	))
	svb.add_child(insp_card)

	_inspector_rtl = RichTextLabel.new()
	_inspector_rtl.bbcode_enabled = true
	_inspector_rtl.fit_content = true
	_inspector_rtl.scroll_active = false
	_inspector_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_inspector_rtl.add_theme_font_size_override("normal_font_size", 12)
	insp_card.add_child(_inspector_rtl)

	_loss_rtl = RichTextLabel.new()
	_loss_rtl.bbcode_enabled = true
	_loss_rtl.fit_content = true
	_loss_rtl.scroll_active = false
	_loss_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_loss_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_loss_rtl)

	_x1_lbl.text = "%.2f" % _x_in.x
	_x2_lbl.text = "%.2f" % _x_in.y
	_lr_lbl.text = "%.2f" % _lr


func _stop_auto() -> void:
	_auto_train = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动学习循环"


func _init_network(seed_val: int) -> void:
	_rng.seed = seed_val
	_step_num = 0
	_loss_history.clear()
	_pred_history.clear()
	_grad_history.clear()
	_stop_auto()
	_update_flash = 0.0

	_weights.clear()
	_biases.clear()
	_grad_w.clear()
	_grad_b.clear()
	_z_vals.clear()
	_a_vals.clear()
	_deltas.clear()

	for l in range(LAYER_SIZES.size()):
		var n := LAYER_SIZES[l]
		var z := PackedFloat64Array()
		var a := PackedFloat64Array()
		var d := PackedFloat64Array()
		z.resize(n)
		a.resize(n)
		d.resize(n)
		_z_vals.append(z)
		_a_vals.append(a)
		_deltas.append(d)

	for l in range(LAYER_SIZES.size() - 1):
		var n_in := LAYER_SIZES[l]
		var n_out := LAYER_SIZES[l + 1]
		var w_mat: Array = []
		var gw_mat: Array = []
		var b_vec := PackedFloat64Array()
		var gb_vec := PackedFloat64Array()
		b_vec.resize(n_out)
		gb_vec.resize(n_out)
		for j in range(n_out):
			var row := PackedFloat64Array()
			var grow := PackedFloat64Array()
			row.resize(n_in)
			grow.resize(n_in)
			for i in range(n_in):
				row[i] = _rng.randfn(0.0, 0.85)
			w_mat.append(row)
			gw_mat.append(grow)
			b_vec[j] = _rng.randfn(0.0, 0.25)
		_weights.append(w_mat)
		_grad_w.append(gw_mat)
		_biases.append(b_vec)
		_grad_b.append(gb_vec)


func _sigmoid(z: float) -> float:
	return 1.0 / (1.0 + exp(-clampf(z, -18.0, 18.0)))


func _run_forward() -> void:
	var a0: PackedFloat64Array = _a_vals[0]
	a0[0] = _x_in.x
	a0[1] = _x_in.y
	_a_vals[0] = a0
	_z_vals[0] = a0.duplicate()

	for l in range(LAYER_SIZES.size() - 1):
		var prev_a: PackedFloat64Array = _a_vals[l]
		var cur_z: PackedFloat64Array = _z_vals[l + 1]
		var cur_a: PackedFloat64Array = _a_vals[l + 1]
		var w_mat: Array = _weights[l]
		var b_vec: PackedFloat64Array = _biases[l]
		for j in range(LAYER_SIZES[l + 1]):
			var row: PackedFloat64Array = w_mat[j]
			var s := float(b_vec[j])
			for i in range(LAYER_SIZES[l]):
				s += float(row[i]) * float(prev_a[i])
			cur_z[j] = s
			cur_a[j] = _sigmoid(s)
		_z_vals[l + 1] = cur_z
		_a_vals[l + 1] = cur_a


func _get_loss() -> float:
	var y_hat := float((_a_vals[LAYER_SIZES.size() - 1] as PackedFloat64Array)[0])
	return 0.5 * (y_hat - _y_target) * (y_hat - _y_target)


func _get_grad_norm() -> float:
	var s := 0.0
	for l in range(LAYER_SIZES.size() - 1):
		var gw_mat: Array = _grad_w[l]
		for j in range(LAYER_SIZES[l + 1]):
			var grow: PackedFloat64Array = gw_mat[j]
			for i in range(LAYER_SIZES[l]):
				var g := float(grow[i])
				s += g * g
	return sqrt(s)


func _record_metrics_point() -> void:
	var y_hat := float((_a_vals[LAYER_SIZES.size() - 1] as PackedFloat64Array)[0])
	_loss_history.append(_get_loss())
	_pred_history.append(y_hat)
	_grad_history.append(_get_grad_norm())
	if _loss_history.size() > 80:
		_loss_history.remove_at(0)
		_pred_history.remove_at(0)
		_grad_history.remove_at(0)


func _run_backward() -> void:
	var last := LAYER_SIZES.size() - 1
	var y_hat := float((_a_vals[last] as PackedFloat64Array)[0])
	var d_last: PackedFloat64Array = _deltas[last]
	d_last[0] = (y_hat - _y_target) * y_hat * (1.0 - y_hat)
	_deltas[last] = d_last

	for l in range(last - 1, -1, -1):
		var next_d: PackedFloat64Array = _deltas[l + 1]
		var cur_a: PackedFloat64Array = _a_vals[l]
		var w_mat: Array = _weights[l]
		var gw_mat: Array = _grad_w[l]
		var gb_vec: PackedFloat64Array = _grad_b[l]

		for j in range(LAYER_SIZES[l + 1]):
			gb_vec[j] = float(next_d[j])
			var grow: PackedFloat64Array = gw_mat[j]
			for i in range(LAYER_SIZES[l]):
				grow[i] = float(next_d[j]) * float(cur_a[i])
			gw_mat[j] = grow
		_grad_w[l] = gw_mat
		_grad_b[l] = gb_vec

		if l > 0:
			var cur_d: PackedFloat64Array = _deltas[l]
			for i in range(LAYER_SIZES[l]):
				var back_sum := 0.0
				for j in range(LAYER_SIZES[l + 1]):
					var row: PackedFloat64Array = w_mat[j]
					back_sum += float(next_d[j]) * float(row[i])
				var ai := float(cur_a[i])
				cur_d[i] = back_sum * ai * (1.0 - ai)
			_deltas[l] = cur_d


func _apply_update() -> void:
	_step_num += 1
	for l in range(LAYER_SIZES.size() - 1):
		var w_mat: Array = _weights[l]
		var gw_mat: Array = _grad_w[l]
		var b_vec: PackedFloat64Array = _biases[l]
		var gb_vec: PackedFloat64Array = _grad_b[l]
		for j in range(LAYER_SIZES[l + 1]):
			var row: PackedFloat64Array = w_mat[j]
			var grow: PackedFloat64Array = gw_mat[j]
			for i in range(LAYER_SIZES[l]):
				row[i] = float(row[i]) - _lr * float(grow[i])
			w_mat[j] = row
			b_vec[j] = float(b_vec[j]) - _lr * float(gb_vec[j])
		_weights[l] = w_mat
		_biases[l] = b_vec

	_run_forward()
	_run_backward()
	_record_metrics_point()


func _trigger_phase(p: int) -> void:
	_phase = p
	match p:
		Phase.FORWARD:
			_run_forward()
			_pulse_dir = 1
			_pulse_progress = 0.0
			_phase_hold = 0.0
			pulse_symbol("a", 0.75)
		Phase.LOSS:
			_run_forward()
			_pulse_dir = 0
			_phase_hold = 0.48
			pulse_symbol("loss", 0.75)
		Phase.BACKWARD:
			_run_forward()
			_run_backward()
			_pulse_dir = -1
			_pulse_progress = float(LAYER_SIZES.size() - 1)
			_phase_hold = 0.0
			pulse_symbol("chain", 0.85)
			pulse_symbol("grad", 0.85)
		Phase.UPDATE:
			_apply_update()
			_pulse_dir = 0
			_update_flash = 1.0
			_phase_hold = 0.45
			pulse_symbol("w", 0.75)
			pulse_symbol("grad", 0.75)
	_update_ui_text()
	_canvas.queue_redraw()
	_metrics_canvas.queue_redraw()


func step_forward() -> void:
	_stop_auto()
	match _phase:
		Phase.IDLE, Phase.UPDATE:
			_trigger_phase(Phase.FORWARD)
		Phase.FORWARD:
			_trigger_phase(Phase.LOSS)
		Phase.LOSS:
			_trigger_phase(Phase.BACKWARD)
		Phase.BACKWARD:
			_trigger_phase(Phase.UPDATE)


func reset_lab() -> void:
	_init_network(77)
	_run_forward()
	_run_backward()
	_record_metrics_point()
	_trigger_phase(Phase.FORWARD)


func _process(delta: float) -> void:
	var needs_draw := false
	var speed := _anim_speed

	if _update_flash > 0.0:
		_update_flash = maxf(0.0, _update_flash - delta * 2.2 * speed)
		needs_draw = true

	if _pulse_dir != 0:
		_pulse_progress += float(_pulse_dir) * delta * 2.4 * speed
		if _pulse_dir > 0 and _pulse_progress >= float(LAYER_SIZES.size() - 1):
			_pulse_progress = float(LAYER_SIZES.size() - 1)
			_pulse_dir = 0
			if _auto_train:
				_trigger_phase(Phase.LOSS)
		elif _pulse_dir < 0 and _pulse_progress <= 0.0:
			_pulse_progress = 0.0
			_pulse_dir = 0
			if _auto_train:
				_trigger_phase(Phase.UPDATE)
		needs_draw = true
	elif _auto_train:
		_phase_hold -= delta * speed
		if _phase_hold <= 0.0:
			if _phase == Phase.LOSS:
				_trigger_phase(Phase.BACKWARD)
			elif _phase == Phase.UPDATE:
				if _get_loss() < 0.0004 or _step_num >= 80:
					_stop_auto()
				else:
					_trigger_phase(Phase.FORWARD)
			else:
				_trigger_phase(Phase.FORWARD)
			needs_draw = true

	if needs_draw:
		_canvas.queue_redraw()


func _update_ui_text() -> void:
	var phase_names := {
		Phase.IDLE: "准备就绪",
		Phase.FORWARD: "① 前向传播 · 信号向右流动",
		Phase.LOSS: "② 计算误差 · 对比 ŷ 与 y",
		Phase.BACKWARD: "③ 反向传播 · 梯度向左回传",
		Phase.UPDATE: "④ 更新权重 · w ← w - η∂L/∂w"
	}
	_phase_lbl.text = str(phase_names.get(_phase, ""))

	var y_hat := float((_a_vals[LAYER_SIZES.size() - 1] as PackedFloat64Array)[0])
	var loss_v := _get_loss()
	var gnorm := _get_grad_norm()
	_loss_rtl.text = (
		"[color=%s]迭代步:[/color] %d   [color=%s]预测 ŷ:[/color] %.4f\n" +
		"[color=%s]Loss:[/color] %.5f   [color=%s]‖∇w‖₂:[/color] %.4f"
	) % [
		Palette.HEX_TEXT, _step_num, Palette.HEX_CYAN, y_hat,
		Palette.HEX_CORAL, loss_v, Palette.HEX_GOLD, gnorm
	]

	var l := _sel_layer
	var i := _sel_from
	var j := _sel_to
	var w_val := float(((_weights[l] as Array)[j] as PackedFloat64Array)[i])
	var a_prev := float((_a_vals[l] as PackedFloat64Array)[i])
	var a_cur := float((_a_vals[l + 1] as PackedFloat64Array)[j])
	var sig_p := a_cur * (1.0 - a_cur)
	var delta_j := float((_deltas[l + 1] as PackedFloat64Array)[j])
	var dw := float(((_grad_w[l] as Array)[j] as PackedFloat64Array)[i])
	var w_next := w_val - _lr * dw
	var up_err := delta_j / maxf(sig_p, 1e-6)

	_inspector_rtl.text = (
		"[b][color=%s]选中边：第 %d→%d 层 w(%d→%d)[/color][/b]\n" +
		"当前 [color=%s]w=%+.3f[/color]  上游 [color=%s]a_prev=%.3f[/color]\n" +
		"∂L/∂a = [color=%s]%+.4f[/color]\n" +
		"σ'(z) = [color=%s]%.4f[/color]\n" +
		"∂z/∂w = [color=%s]%.4f[/color]\n" +
		"[b][color=%s]⇒ ∂L/∂w = %+.5f[/color][/b]\n" +
		"w_new = [color=%s]%+.3f[/color]"
	) % [
		Palette.HEX_VIOLET, l + 1, l + 2, i + 1, j + 1,
		Palette.HEX_CYAN if w_val >= 0.0 else Palette.HEX_CORAL, w_val,
		Palette.HEX_CYAN, a_prev,
		Palette.HEX_CORAL, up_err,
		Palette.HEX_VIOLET, sig_p,
		Palette.HEX_CYAN, a_prev,
		Palette.HEX_GOLD, dw,
		Palette.HEX_EMERALD, w_next
	]

	emit_formula(
		"反向传播 · 链式法则",
		[
			{"key": "grad", "text": "∂L/∂w", "color": Palette.HEX_GOLD},
			{"key": "", "text": " = ", "color": Palette.HEX_TEXT},
			{"key": "loss", "text": "(∂L/∂a)", "color": Palette.HEX_CORAL},
			{"key": "", "text": "·", "color": Palette.HEX_TEXT},
			{"key": "chain", "text": "σ'(z)", "color": Palette.HEX_VIOLET},
			{"key": "", "text": "·", "color": Palette.HEX_TEXT},
			{"key": "a", "text": "a_prev", "color": Palette.HEX_CYAN},
			{"key": "", "text": "  |  ", "color": Palette.HEX_MUTED},
			{"key": "w", "text": "w", "color": Palette.HEX_EMERALD},
			{"key": "", "text": " ← w - η·", "color": Palette.HEX_TEXT},
			{"key": "grad", "text": "∂L/∂w", "color": Palette.HEX_GOLD}
		],
		"[color=%s]ŷ=%.3f[/color]  [color=%s]L=%.4f[/color]  [color=%s]∂L/∂w=%+.4f[/color]  [color=%s]w:%+.2f→%+.2f[/color]" % [
			Palette.HEX_CYAN, y_hat, Palette.HEX_CORAL, loss_v, Palette.HEX_GOLD, dw,
			Palette.HEX_EMERALD, w_val, w_next
		],
		"一次前向算出预测与误差，一次反向扫描同步拿到全网所有权重的梯度。",
		"链式法则把总误差 L 对任意权重 w 的灵敏度，拆解为三项局部导数的连乘。",
		"[b][color=#FBBF24]一、逐符号拆解[/color][/b]\n• [color=#FBBF24][b]∂L/∂w[/b][/color]：总损失 L 对某根权重 w 的偏导（梯度），决定这根连边该调大还是调小。\n• [color=#FB7185][b]∂L/∂a[/b][/color]：从更靠近输出的后层传回来的误差信号——输出层就是 (ŷ - y)，隐藏层则是所有下游连边加权汇总 Σ(δ_next · w_next)。\n• [color=#A78BFA][b]σ'(z)[/b][/color]：当前神经元激活函数的局部导数（Sigmoid 满足 σ'(z) = a(1-a)）。\n• [color=#38BDF8][b]a_prev[/b][/color]：这条连边上游神经元的激活值（因为 z = Σ w·a_prev + b，所以 ∂z/∂w = a_prev）。\n• [color=#34D399][b]w ← w - η · ∂L/∂w[/b][/color]：全网每根权重同时按梯度反方向迈一步。\n\n[b][color=#38BDF8]二、为什么叫“反向”传播？[/color][/b]\n因为每一层的 ∂L/∂a 都复用后一层已经算好的局部误差 δ，从输出往输入扫一遍就能一次性算出全网成百上千亿个参数的梯度！"
	)


func _compute_layout() -> void:
	_node_positions.clear()
	var sz := _canvas.size
	var pad_x := 76.0
	var pad_top := 66.0
	var pad_bot := 46.0
	var usable_w := maxf(sz.x - pad_x * 2.0, 100.0)
	var usable_h := maxf(sz.y - pad_top - pad_bot, 90.0)

	var num_l := LAYER_SIZES.size()
	for l in range(num_l):
		var x := pad_x + (float(l) / float(num_l - 1)) * usable_w
		var n := LAYER_SIZES[l]
		var layer_pts: Array[Vector2] = []
		for i in range(n):
			var frac := 0.5 if n == 1 else (float(i) + 0.5) / float(n)
			var y := pad_top + frac * usable_h
			layer_pts.append(Vector2(x, y))
		_node_positions.append(layer_pts)


func _dist_point_to_seg(p: Vector2, a: Vector2, b: Vector2) -> float:
	var ab := b - a
	var l2 := ab.length_squared()
	if l2 < 1e-5:
		return p.distance_to(a)
	var t := clampf((p - a).dot(ab) / l2, 0.0, 1.0)
	return p.distance_to(a + ab * t)


func _find_nearest_edge(pos: Vector2) -> Dictionary:
	if _node_positions.is_empty():
		return {}
	var best_d := 14.0
	var best := {}
	for l in range(LAYER_SIZES.size() - 1):
		var pts_a: Array = _node_positions[l]
		var pts_b: Array = _node_positions[l + 1]
		for i in range(pts_a.size()):
			for j in range(pts_b.size()):
				var d := _dist_point_to_seg(pos, pts_a[i], pts_b[j])
				if d < best_d:
					best_d = d
					best = {"l": l, "i": i, "j": j}
	return best


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_LEFT and mb.pressed:
			var hit := _find_nearest_edge(mb.position)
			if not hit.is_empty():
				_sel_layer = int(hit["l"])
				_sel_from = int(hit["i"])
				_sel_to = int(hit["j"])
				pulse_symbol("grad", 0.65)
				_update_ui_text()
				_canvas.queue_redraw()
	elif event is InputEventMouseMotion:
		var mm: InputEventMouseMotion = event
		var hit := _find_nearest_edge(mm.position)
		if hit != _hover_edge:
			_hover_edge = hit
			_canvas.queue_redraw()


func _draw_phase_ribbon() -> void:
	var pills := [
		[Phase.FORWARD, "① 前向传播", Palette.CYAN],
		[Phase.LOSS, "② 计算误差", Palette.CORAL],
		[Phase.BACKWARD, "③ 反向传播", Palette.GOLD],
		[Phase.UPDATE, "④ 更新权重", Palette.EMERALD]
	]
	var x := 12.0
	var y := 8.0
	for item in pills:
		var ph: int = item[0]
		var lbl: String = item[1]
		var col: Color = item[2]
		var active := (_phase == ph)
		var rect := Rect2(x, y, 96.0, 24.0)
		var bg := Color(col.r, col.g, col.b, 0.28) if active else Color(0.08, 0.11, 0.18, 0.72)
		var bd := col if active else Color(0.24, 0.32, 0.46, 0.55)
		_canvas.draw_rect(rect, bg, true)
		_canvas.draw_rect(rect, bd, false, 1.8 if active else 1.0)
		Palette.draw_text(_canvas, Palette.font_bold if active else Palette.font_ui, Vector2(x + 10.0, y + 16.5), lbl, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if active else Palette.TEXT_MUTED)
		x += 104.0


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 80.0 or sz.y < 80.0:
		return
	_compute_layout()
	_draw_phase_ribbon()

	var headers := ["输入层 x", "隐藏层 1", "隐藏层 2", "输出层 ŷ"]
	for l in range(LAYER_SIZES.size()):
		var lx: float = (_node_positions[l][0] as Vector2).x
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(lx - 30.0, 52.0), headers[l], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.TEXT_MUTED)

	# 1. Weighted edges
	for l in range(LAYER_SIZES.size() - 1):
		var pts_a: Array = _node_positions[l]
		var pts_b: Array = _node_positions[l + 1]
		var w_mat: Array = _weights[l]
		var gw_mat: Array = _grad_w[l]
		for j in range(LAYER_SIZES[l + 1]):
			var row: PackedFloat64Array = w_mat[j]
			var grow: PackedFloat64Array = gw_mat[j]
			for i in range(LAYER_SIZES[l]):
				var p1: Vector2 = pts_a[i]
				var p2: Vector2 = pts_b[j]
				var w_val := float(row[i])
				var dw := float(grow[i])
				var is_sel := (l == _sel_layer and i == _sel_from and j == _sel_to)
				var is_hov := (not _hover_edge.is_empty() and int(_hover_edge["l"]) == l and int(_hover_edge["i"]) == i and int(_hover_edge["j"]) == j)

				var base_col := Palette.CYAN if w_val >= 0.0 else Palette.CORAL
				if _update_flash > 0.01:
					base_col = base_col.lerp(Palette.EMERALD, _update_flash * 0.72)
				var thick := clampf(1.2 + absf(w_val) * 2.2, 1.2, 5.2)

				if is_sel:
					Palette.draw_glow_line(_canvas, p1, p2, Palette.GOLD, thick + 1.6, 0.42)
				elif is_hov:
					Palette.draw_glow_line(_canvas, p1, p2, Color.WHITE, thick + 1.2, 0.35)
				else:
					Palette.draw_glow_line(_canvas, p1, p2, Color(base_col.r, base_col.g, base_col.b, 0.74), thick, 0.16 + _update_flash * 0.25)

				if _pulse_dir != 0:
					var seg_t := _pulse_progress - float(l)
					if seg_t >= 0.0 and seg_t <= 1.0:
						var pos := p1.lerp(p2, seg_t)
						var pcol := Palette.CYAN if _pulse_dir > 0 else Palette.GOLD
						Palette.draw_glow_dot(_canvas, pos, 5.8, pcol, Color.WHITE)

				if is_sel or is_hov:
					var mid := p1.lerp(p2, 0.46) + Vector2(0, -8)
					var lbl := ("∂L/∂w=%+.3f" % dw) if (_phase == Phase.BACKWARD) else ("w=%+.2f" % w_val)
					_canvas.draw_rect(Rect2(mid - Vector2(44, 12), Vector2(90, 19)), Color(0.04, 0.06, 0.11, 0.92), true)
					_canvas.draw_rect(Rect2(mid - Vector2(44, 12), Vector2(90, 19)), Palette.GOLD, false, 1.0)
					Palette.draw_text(_canvas, Palette.font_math, mid + Vector2(-39, 2), lbl, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# 2. Neurons
	for l in range(LAYER_SIZES.size()):
		var pts: Array = _node_positions[l]
		var a_vec: PackedFloat64Array = _a_vals[l]
		var d_vec: PackedFloat64Array = _deltas[l]
		for i in range(LAYER_SIZES[l]):
			var pos: Vector2 = pts[i]
			var av := float(a_vec[i])
			var r := 24.0 if l == LAYER_SIZES.size() - 1 else 21.0

			var halo_col := Palette.CYAN
			if l == LAYER_SIZES.size() - 1 and _phase == Phase.LOSS:
				halo_col = Palette.CORAL
				_canvas.draw_circle(pos, r * 1.9, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.28))
			elif _phase == Phase.BACKWARD and l > 0:
				halo_col = Palette.GOLD
				_canvas.draw_circle(pos, r * 1.65, Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, clampf(absf(float(d_vec[i])) * 1.5, 0.10, 0.36)))
			elif _update_flash > 0.05:
				halo_col = Palette.EMERALD
				_canvas.draw_circle(pos, r * 1.6, Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, _update_flash * 0.28))
			else:
				_canvas.draw_circle(pos, r * 1.4, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.14))

			var fill_t := clampf((av + 0.3) / 1.3, 0.0, 1.0)
			var fill_col := Color(0.08, 0.11, 0.19, 1.0).lerp(Color(0.14, 0.38, 0.56, 1.0), fill_t)
			_canvas.draw_circle(pos, r, fill_col)
			_canvas.draw_arc(pos, r, 0.0, TAU, 32, halo_col, 2.2, true)
			Palette.draw_text(_canvas, Palette.font_math, pos + Vector2(-17, 4), "%.2f" % av, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.TEXT_MAIN)

			if _phase == Phase.BACKWARD and l > 0:
				Palette.draw_text(_canvas, Palette.font_math, pos + Vector2(-30, r + 14), "δ=%+.3f" % float(d_vec[i]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# 3. Output target readout
	var out_pos: Vector2 = _node_positions[LAYER_SIZES.size() - 1][0]
	var y_hat := float((_a_vals[LAYER_SIZES.size() - 1] as PackedFloat64Array)[0])
	Palette.draw_text(_canvas, Palette.font_math, Vector2(out_pos.x - 42, out_pos.y + 42), "目标 y=%.1f" % _y_target, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(out_pos.x - 42, out_pos.y + 58), "差=%+.3f" % (y_hat - _y_target), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)


func _on_metrics_canvas_draw() -> void:
	var sz := _metrics_canvas.size
	if sz.x < 60.0 or sz.y < 36.0:
		return
	var pad_l := 44.0
	var pad_r := 18.0
	var pad_t := 10.0
	var pad_b := 20.0
	var w := sz.x - pad_l - pad_r
	var h := sz.y - pad_t - pad_b

	# Subtle grid + axes
	for frac: float in [0.0, 0.5, 1.0]:
		var gy: float = pad_t + frac * h
		_metrics_canvas.draw_line(Vector2(pad_l, gy), Vector2(pad_l + w, gy), Palette.GRID_DIM, 1.0)
	_metrics_canvas.draw_line(Vector2(pad_l, pad_t), Vector2(pad_l, pad_t + h), Palette.AXIS_COLOR, 1.2)
	_metrics_canvas.draw_line(Vector2(pad_l, pad_t + h), Vector2(pad_l + w, pad_t + h), Palette.AXIS_COLOR, 1.2)

	var n := _loss_history.size()
	var max_x := maxi(n - 1, 10)

	# Target y dashed reference line if pred curve is shown
	if _show_pred_curve:
		var ty := pad_t + (1.0 - clampf(_y_target, 0.0, 1.0)) * h
		for seg in range(0, 36, 2):
			var x0 := pad_l + float(seg) / 36.0 * w
			var x1 := pad_l + float(seg + 1) / 36.0 * w
			_metrics_canvas.draw_line(Vector2(x0, ty), Vector2(x1, ty), Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.55), 1.4)

	# 1. Loss curve (scaled 0 .. max_loss, min 0.25)
	if _show_loss_curve and n >= 1:
		var max_l := 0.25
		for lv in _loss_history:
			max_l = maxf(max_l, lv)
		var pts := PackedVector2Array()
		for idx in range(n):
			var x := pad_l + float(idx) / float(max_x) * w
			var y := pad_t + (1.0 - clampf(_loss_history[idx] / max_l, 0.0, 1.0)) * h
			pts.append(Vector2(x, y))
		if pts.size() >= 2:
			Palette.draw_glow_polyline(_metrics_canvas, pts, Palette.CORAL, 2.2, 0.26)
		Palette.draw_glow_dot(_metrics_canvas, pts[pts.size() - 1], 4.2, Palette.CORAL, Color.WHITE)
		Palette.draw_text(_metrics_canvas, Palette.font_math, Vector2(4, pad_t + 10), "%.2f" % max_l, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL)

	# 2. Prediction y_hat curve (0 .. 1)
	if _show_pred_curve and n >= 1:
		var pts := PackedVector2Array()
		for idx in range(n):
			var x := pad_l + float(idx) / float(max_x) * w
			var y := pad_t + (1.0 - clampf(_pred_history[idx], 0.0, 1.0)) * h
			pts.append(Vector2(x, y))
		if pts.size() >= 2:
			Palette.draw_glow_polyline(_metrics_canvas, pts, Palette.CYAN, 2.2, 0.24)
		Palette.draw_glow_dot(_metrics_canvas, pts[pts.size() - 1], 4.0, Palette.CYAN, Color.WHITE)

	# 3. Gradient norm curve (scaled 0 .. max_g)
	if _show_grad_curve and n >= 1:
		var max_g := 0.15
		for gv in _grad_history:
			max_g = maxf(max_g, gv)
		var pts := PackedVector2Array()
		for idx in range(n):
			var x := pad_l + float(idx) / float(max_x) * w
			var y := pad_t + (1.0 - clampf(_grad_history[idx] / max_g, 0.0, 1.0)) * h
			pts.append(Vector2(x, y))
		if pts.size() >= 2:
			Palette.draw_glow_polyline(_metrics_canvas, pts, Palette.GOLD, 2.0, 0.24)
		Palette.draw_glow_dot(_metrics_canvas, pts[pts.size() - 1], 3.8, Palette.GOLD, Color.WHITE)

	Palette.draw_text(_metrics_canvas, Palette.font_math, Vector2(18, pad_t + h), "0", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)
	Palette.draw_text(_metrics_canvas, Palette.font_math, Vector2(pad_l + w - 58, pad_t + h + 15), "步数 t=%d" % _step_num, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_DIM)
