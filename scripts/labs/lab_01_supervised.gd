extends LabBase
## Lab 1.1: Supervised Learning, Least-Squares Residuals, Overfitting & L2 Regularization.
## Clean label UI with '?' teaching badges (hover preview + click full explanation).

var _canvas: Control
var _preset_opt: OptionButton
var _deg_slider: HSlider
var _deg_val_lbl: Label
var _lam_slider: HSlider
var _lam_val_lbl: Label
var _w_slider: HSlider
var _w_val_lbl: Label
var _b_slider: HSlider
var _b_val_lbl: Label
var _manual_box: VBoxContainer
var _chk_squares: CheckButton
var _chk_test: CheckButton
var _chk_truth: CheckButton
var _btn_add_test: CheckButton
var _auto_btn: Button
var _metrics_rtl: RichTextLabel
var _auto_demo: bool = false
var _auto_timer: float = 0.0

var _train_pts: Array[Vector2] = []
var _test_pts: Array[Vector2] = []
var _preset_idx: int = 1

var _degree: int = 1
var _lambda_reg: float = 0.0
var _coeffs: PackedFloat64Array = PackedFloat64Array([0.0, 0.5])
var _target_coeffs: PackedFloat64Array = PackedFloat64Array([0.0, 0.5])
var _manual_linear: bool = false
var _show_squares: bool = true
var _show_test: bool = true
var _show_truth: bool = false
var _add_as_test: bool = false

var _drag_is_test: bool = false
var _drag_idx: int = -1
var _hover_is_test: bool = false
var _hover_idx: int = -1

const X_MIN := -1.15
const X_MAX := 1.15
const Y_MIN := -1.15
const Y_MAX := 1.15


func get_lab_id() -> String:
	return "lab_01"


func get_lab_title() -> String:
	return "1.1 监督学习 · 拟合、残差与过拟合"


func _ready() -> void:
	_build_ui()
	_load_preset(1)


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Interactive 2D Plot Canvas ---
	var plot_panel := PanelContainer.new()
	plot_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	plot_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.050, 0.068, 0.115, 0.90), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(plot_panel)

	var plot_wrap := Control.new()
	plot_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	plot_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot_panel.add_child(plot_wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.mouse_filter = Control.MOUSE_FILTER_STOP
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	plot_wrap.add_child(_canvas)

	# Canvas interaction help badge in top-right of plot
	var plot_help := HelpBadge.new(
		"画布交互说明",
		"左键空白加点 · 拖拽任意点实时重算 · 右键删点",
		"[b][color=#38BDF8]交互操作指南[/color][/b]\n• [b]左键点击空白[/b]：添加新的训练点（或打开右侧开关添加测试点）。\n• [b]按住拖拽任意点[/b]：移动样本位置，观察最小二乘拟合曲线如何实时响应。\n• [b]右键点击数据点[/b]：删除该样本。\n\n[b][color=#FBBF24]动手试试[/color][/b]\n把某一个训练点远远拖离直线，观察「平方误差方块」是如何把整条直线猛地拽偏的！"
	)
	plot_help.anchor_left = 1.0
	plot_help.anchor_right = 1.0
	plot_help.offset_left = -30
	plot_help.offset_right = -8
	plot_help.offset_top = 8
	plot_help.offset_bottom = 30
	plot_wrap.add_child(plot_help)

	# --- Right: Compact Control Sidebar ---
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
		"数据集预设", Palette.CYAN,
		"数据集与监督学习",
		"不同数据分布用于演示欠拟合、过拟合以及异常值对最小二乘的影响。",
		"[b][color=#38BDF8]三种经典教学场景[/color][/b]\n• [b]① 线性分布[/b]：直观理解斜率 w、截距 b 与最小二乘最优解。\n• [b]② 正弦带噪[/b]：低阶欠拟合 → 中阶最佳泛化 → 高阶剧烈震荡过拟合。\n• [b]③ 离群异常点[/b]：因为损失是误差的[b]平方[/b]，单个离群点会产生巨大的拉力，把直线拉偏。"
	))

	_preset_opt = Palette.make_option_button()
	_preset_opt.add_item("① 线性分布", 0)
	_preset_opt.add_item("② 正弦带噪", 1)
	_preset_opt.add_item("③ 离群异常点", 2)
	_preset_opt.select(1)
	_preset_opt.item_selected.connect(_load_preset)
	svb.add_child(_preset_opt)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_header(
		"模型复杂度与正则化", Palette.VIOLET,
		"偏差-方差权衡与过拟合",
		"模型太简单会欠拟合，太复杂会死记噪声导致过拟合；正则化可抑制过拟合。",
		"[b][color=#A78BFA]记住训练集 ≠ 学会规律[/color][/b]\n模型表达能力（多项式阶数 d）越高，越容易穿过每一个训练点，但这往往是在拟合随机噪声。\n\n[b][color=#34D399]核心原则[/color][/b]\n我们的真正目标是让[b]未见过的测试集[/b]误差最小，而不是把训练集误差压到 0。"
	))

	# Polynomial degree slider
	var deg_hdr := Palette.make_param_header(
		"多项式阶数 d", Palette.VIOLET,
		"多项式阶数 d",
		"控制曲线的弯曲自由度：d=1 是直线，d=8 最多可拐 7 个弯。",
		"[b][color=#A78BFA]阶数 d 如何影响曲线[/color][/b]\nŷ = w₀ + w₁x + w₂x² + … + w_d xᵈ\n• [b]d = 1[/b]：只能画直线，遇到弯曲规律会「欠拟合」。\n• [b]d = 3[/b]：刚好贴合正弦趋势，训练与测试误差都很低。\n• [b]d = 7~8[/b]：强行穿过所有带噪训练点，在样本之间剧烈甩尾，测试误差飙升！"
	)
	svb.add_child(deg_hdr["row"])
	_deg_val_lbl = deg_hdr["value_label"]

	_deg_slider = HSlider.new()
	_deg_slider.min_value = 1
	_deg_slider.max_value = 8
	_deg_slider.step = 1
	_deg_slider.value = 1
	_deg_slider.value_changed.connect(_on_degree_changed)
	svb.add_child(_deg_slider)

	# L2 regularization slider
	var lam_hdr := Palette.make_param_header(
		"L2 正则惩罚 λ", Palette.EMERALD,
		"L2 正则化 / 岭回归",
		"在损失中加入 λ‖w‖²，惩罚过大的权重，把剧烈震荡的过拟合曲线拉平滑。",
		"[b][color=#34D399]为什么惩罚权重大小能防过拟合？[/color][/b]\n高阶过拟合曲线之所以剧烈上下甩动，往往依靠高达几百上千的正负系数互相抵消。\n\n加入 [b]λ‖w‖²[/b] 后，模型被迫在「贴近训练点」和「保持系数小而平滑」之间做取舍——宁可对每个训练点略有一点误差，也要换取在新样本上不崩塌。\n\n[b][color=#FBBF24]动手试试[/color][/b]\n先把阶数拉到 d=8，再慢慢拖动 λ，观察右侧 ‖w‖₂ 和测试 MSE 同步暴跌！"
	)
	svb.add_child(lam_hdr["row"])
	_lam_val_lbl = lam_hdr["value_label"]

	_lam_slider = HSlider.new()
	_lam_slider.min_value = 0.0
	_lam_slider.max_value = 100.0
	_lam_slider.step = 1.0
	_lam_slider.value = 0.0
	_lam_slider.value_changed.connect(_on_lambda_changed)
	svb.add_child(_lam_slider)

	# Manual w / b sliders
	_manual_box = VBoxContainer.new()
	_manual_box.add_theme_constant_override("separation", 5)
	svb.add_child(_manual_box)

	var w_hdr := Palette.make_param_header("手动斜率 w", Palette.CYAN)
	_manual_box.add_child(w_hdr["row"])
	_w_val_lbl = w_hdr["value_label"]

	_w_slider = HSlider.new()
	_w_slider.min_value = -2.0
	_w_slider.max_value = 2.0
	_w_slider.step = 0.02
	_w_slider.value = 0.5
	_w_slider.value_changed.connect(_on_manual_w_changed)
	_manual_box.add_child(_w_slider)

	var b_hdr := Palette.make_param_header("手动截距 b", Palette.GOLD)
	_manual_box.add_child(b_hdr["row"])
	_b_val_lbl = b_hdr["value_label"]

	_b_slider = HSlider.new()
	_b_slider.min_value = -1.2
	_b_slider.max_value = 1.2
	_b_slider.step = 0.02
	_b_slider.value = 0.0
	_b_slider.value_changed.connect(_on_manual_b_changed)
	_manual_box.add_child(_b_slider)

	var fit_row := HBoxContainer.new()
	fit_row.add_theme_constant_override("separation", 6)
	svb.add_child(fit_row)

	var btn_fit := Button.new()
	btn_fit.text = "演示下一步"
	btn_fit.focus_mode = Control.FOCUS_NONE
	btn_fit.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_fit.pressed.connect(step_forward)
	fit_row.add_child(btn_fit)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停演示" if v else "▶ 自动演示"
		if v:
			step_forward()
	)
	fit_row.add_child(_auto_btn)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("可视化图层", Palette.GOLD))

	var t_sq := Palette.make_toggle_with_help(
		"平方误差方块", true,
		"最小二乘的几何含义",
		"每个红色半透明正方形的面积正好等于该点的平方误差 (ŷ - y)²。",
		"[b][color=#FB7185]为什么叫「最小二乘」？[/color][/b]\n从数据点到预测曲线的竖线是残差 e = ŷ - y。以它为边长画正方形，面积就是 e²。\n\n均方误差 MSE 就是所有正方形面积的平均值。最小二乘法的目标，就是调整曲线使所有红色方块的总面积最小！"
	)
	_chk_squares = t_sq["check"]
	_chk_squares.toggled.connect(func(v: bool) -> void:
		_show_squares = v
		_canvas.queue_redraw()
	)
	svb.add_child(t_sq["row"])

	var t_te := Palette.make_toggle_with_help(
		"未见测试集", true,
		"训练集 vs 测试集",
		"青色圆点参与训练；珊瑚菱形点模型从未见过，用来检验真实泛化能力。",
		"[b][color=#38BDF8]训练集（青色圆点）[/color][/b]：相当于平时的练习题，模型靠它们调整参数。\n[b][color=#FB7185]测试集（珊瑚菱形）[/color][/b]：相当于期末考试的新题，绝对不能提前给模型看。\n\n过拟合的典型特征就是：练习题满分（训练 MSE ≈ 0），考试题崩盘（测试 MSE 极高）。"
	)
	_chk_test = t_te["check"]
	_chk_test.toggled.connect(func(v: bool) -> void:
		_show_test = v
		_update_metrics_and_formula()
		_canvas.queue_redraw()
	)
	svb.add_child(t_te["row"])

	var t_tr := Palette.make_toggle_with_help(
		"真实底层规律", false,
		"真实数据生成函数",
		"显示生成这批带噪样本背后的无噪声理想曲线，用于对照模型是否抓住了本质。",
		"[b][color=#34D399]上帝视角对照[/color][/b]\n现实世界的观测数据总是「真实规律 + 随机噪声」。打开绿色虚线可以看到数据的真实规律，检验拟合曲线是在学规律还是在背噪声。"
	)
	_chk_truth = t_tr["check"]
	_chk_truth.toggled.connect(func(v: bool) -> void:
		_show_truth = v
		_canvas.queue_redraw()
	)
	svb.add_child(t_tr["row"])

	var t_add := Palette.make_toggle_with_help(
		"点击添加测试点", false,
		"切换新点类型",
		"关闭时点击画布添加青色训练点；开启时添加珊瑚色测试点。",
		"开启后，左键点击画布空白处会添加新的[color=#FB7185]测试点[/color]（不参与拟合，只计入测试 MSE）；也可随时按住 Shift + 左键快速添加测试点。"
	)
	_btn_add_test = t_add["check"]
	_btn_add_test.toggled.connect(func(v: bool) -> void: _add_as_test = v)
	svb.add_child(t_add["row"])

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_header(
		"实时误差指标", Palette.CORAL,
		"如何读懂误差指标",
		"同时观察训练 MSE、测试 MSE 与权重范数 ‖w‖₂，一眼判断欠拟合还是过拟合。",
		"• [color=#38BDF8]训练 MSE[/color]：训练集上的均方误差。\n• [color=#FB7185]测试 MSE[/color]：未见测试集上的均方误差，决定模型真实好坏。\n• [color=#FBBF24]权重范数 ‖w‖₂[/color]：衡量系数整体有多大，过拟合时往往急剧飙升。"
	))

	_metrics_rtl = RichTextLabel.new()
	_metrics_rtl.bbcode_enabled = true
	_metrics_rtl.fit_content = true
	_metrics_rtl.scroll_active = false
	_metrics_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_metrics_rtl.add_theme_font_size_override("normal_font_size", 13)
	svb.add_child(_metrics_rtl)


func _load_preset(idx: int) -> void:
	_preset_idx = idx
	_train_pts.clear()
	_test_pts.clear()
	_manual_linear = false

	if idx == 0:
		_train_pts = [
			Vector2(-0.88, -0.52), Vector2(-0.62, -0.25), Vector2(-0.35, -0.22),
			Vector2(-0.08, 0.06), Vector2(0.18, 0.28), Vector2(0.45, 0.30),
			Vector2(0.72, 0.62), Vector2(0.92, 0.68)
		]
		_test_pts = [
			Vector2(-0.75, -0.44), Vector2(-0.20, -0.05), Vector2(0.32, 0.25), Vector2(0.80, 0.60)
		]
		_deg_slider.set_value_no_signal(1)
		_degree = 1
	elif idx == 1:
		_train_pts = [
			Vector2(-0.92, -0.46), Vector2(-0.70, -0.78), Vector2(-0.46, -0.42),
			Vector2(-0.22, -0.48), Vector2(0.02, 0.16), Vector2(0.24, 0.44),
			Vector2(0.48, 0.78), Vector2(0.72, 0.42), Vector2(0.92, 0.56)
		]
		_test_pts = [
			Vector2(-0.82, -0.58), Vector2(-0.56, -0.66), Vector2(-0.32, -0.49),
			Vector2(-0.08, -0.14), Vector2(0.36, 0.62), Vector2(0.62, 0.68), Vector2(0.84, 0.48)
		]
		_deg_slider.set_value_no_signal(1)
		_degree = 1
	else:
		_train_pts = [
			Vector2(-0.85, -0.48), Vector2(-0.58, -0.32), Vector2(-0.30, -0.16),
			Vector2(-0.02, 0.02), Vector2(0.28, 0.18), Vector2(0.56, 0.34),
			Vector2(0.84, 0.50), Vector2(0.75, -0.82)
		]
		_test_pts = [
			Vector2(-0.70, -0.40), Vector2(0.14, 0.10), Vector2(0.70, 0.42)
		]
		_deg_slider.set_value_no_signal(1)
		_degree = 1

	_lam_slider.set_value_no_signal(0.0)
	_lambda_reg = 0.0
	_solve_and_snap()


func reset_lab() -> void:
	_auto_demo = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动演示"
	_load_preset(_preset_idx)


func _process(delta: float) -> void:
	if not _auto_demo:
		return
	_auto_timer += delta
	if _auto_timer >= 2.0:
		_auto_timer = 0.0
		step_forward()


func step_forward() -> void:
	if _manual_linear:
		_manual_linear = false
		_solve_and_snap()
		pulse_symbol("w", 0.9)
		pulse_symbol("b", 0.9)
		return

	if _preset_idx == 1:
		if _degree == 1:
			_deg_slider.value = 3
		elif _degree < 7:
			_deg_slider.value = 8
		elif _lambda_reg < 0.005:
			_lam_slider.value = 48.0
		else:
			_lam_slider.value = 0.0
			_deg_slider.value = 1
	else:
		_solve_and_snap()
		pulse_symbol("loss", 0.8)


func _on_degree_changed(v: float) -> void:
	_degree = int(v)
	_manual_linear = false
	_manual_box.visible = (_degree == 1)
	_solve_and_snap()
	pulse_symbol("w", 0.75)


func _on_lambda_changed(v: float) -> void:
	if v <= 0.5:
		_lambda_reg = 0.0
	else:
		_lambda_reg = pow(10.0, -4.0 + (v / 100.0) * 4.0)
	_manual_linear = false
	_solve_and_snap()
	pulse_symbol("lambda", 0.85)


func _on_manual_w_changed(v: float) -> void:
	if _degree != 1:
		return
	_manual_linear = true
	if _coeffs.size() < 2:
		_coeffs = PackedFloat64Array([0.0, v])
	_coeffs[1] = v
	_target_coeffs = _coeffs.duplicate()
	_w_val_lbl.text = "%.2f" % v
	_update_metrics_and_formula()
	pulse_symbol("w", 0.6)
	_canvas.queue_redraw()


func _on_manual_b_changed(v: float) -> void:
	if _degree != 1:
		return
	_manual_linear = true
	if _coeffs.size() < 2:
		_coeffs = PackedFloat64Array([v, 0.0])
	_coeffs[0] = v
	_target_coeffs = _coeffs.duplicate()
	_b_val_lbl.text = "%.2f" % v
	_update_metrics_and_formula()
	pulse_symbol("b", 0.6)
	_canvas.queue_redraw()


func _solve_and_snap() -> void:
	_target_coeffs = _solve_ridge(_train_pts, _degree, _lambda_reg)
	_coeffs = _target_coeffs.duplicate()
	_manual_box.visible = (_degree == 1)
	_deg_val_lbl.text = "d = %d" % _degree
	_lam_val_lbl.text = "0" if _lambda_reg <= 0.0 else ("%.4f" % _lambda_reg)
	if _degree == 1 and _coeffs.size() >= 2:
		_w_slider.set_value_no_signal(clampf(float(_coeffs[1]), -2.0, 2.0))
		_b_slider.set_value_no_signal(clampf(float(_coeffs[0]), -1.2, 1.2))
		_w_val_lbl.text = "%.2f" % float(_coeffs[1])
		_b_val_lbl.text = "%.2f" % float(_coeffs[0])
	_update_metrics_and_formula()
	_canvas.queue_redraw()


func _solve_ridge(pts: Array[Vector2], deg: int, lam: float) -> PackedFloat64Array:
	var m := deg + 1
	var res := PackedFloat64Array()
	res.resize(m)
	if pts.is_empty():
		return res

	var A: Array = []
	for r in range(m):
		var row := PackedFloat64Array()
		row.resize(m + 1)
		A.append(row)

	var n := float(pts.size())
	for p in pts:
		var xp := PackedFloat64Array()
		xp.resize(m)
		xp[0] = 1.0
		for k in range(1, m):
			xp[k] = xp[k - 1] * p.x
		for r in range(m):
			var row: PackedFloat64Array = A[r]
			for c in range(m):
				row[c] += xp[r] * xp[c] / n
			row[m] += xp[r] * p.y / n
			A[r] = row

	for r in range(m):
		var row: PackedFloat64Array = A[r]
		row[r] += 1e-8 + (lam if r > 0 else 0.0)
		A[r] = row

	for col in range(m):
		var pivot := col
		var max_abs := absf(float((A[col] as PackedFloat64Array)[col]))
		for r in range(col + 1, m):
			var val := absf(float((A[r] as PackedFloat64Array)[col]))
			if val > max_abs:
				max_abs = val
				pivot = r
		if pivot != col:
			var tmp = A[col]
			A[col] = A[pivot]
			A[pivot] = tmp
		var piv_row: PackedFloat64Array = A[col]
		var diag := float(piv_row[col])
		if absf(diag) < 1e-12:
			continue
		for r in range(col + 1, m):
			var row: PackedFloat64Array = A[r]
			var factor := float(row[col]) / diag
			for c in range(col, m + 1):
				row[c] -= factor * float(piv_row[c])
			A[r] = row

	for r in range(m - 1, -1, -1):
		var row: PackedFloat64Array = A[r]
		var s := float(row[m])
		for c in range(r + 1, m):
			s -= float(row[c]) * res[c]
		var diag := float(row[r])
		res[r] = s / diag if absf(diag) > 1e-12 else 0.0
	return res


func _eval_poly(x: float) -> float:
	var y := 0.0
	var xp := 1.0
	for k in range(_coeffs.size()):
		y += float(_coeffs[k]) * xp
		xp *= x
	return y


func _eval_truth(x: float) -> float:
	if _preset_idx == 0:
		return 0.66 * x + 0.08
	elif _preset_idx == 1:
		return 0.65 * sin(2.7 * x)
	else:
		return 0.58 * x + 0.02


func _compute_mse(pts: Array[Vector2]) -> float:
	if pts.is_empty():
		return 0.0
	var s := 0.0
	for p in pts:
		var diff := _eval_poly(p.x) - p.y
		s += diff * diff
	return s / float(pts.size())


func _compute_w_norm() -> float:
	var s := 0.0
	for k in range(1, _coeffs.size()):
		s += float(_coeffs[k]) * float(_coeffs[k])
	return sqrt(s)


func _update_metrics_and_formula() -> void:
	var tr_mse := _compute_mse(_train_pts)
	var te_mse := _compute_mse(_test_pts)
	var w_norm := _compute_w_norm()

	var diag_msg := ""
	if _show_test and not _test_pts.is_empty():
		if tr_mse > 0.08 and te_mse > 0.08:
			diag_msg = "[color=%s]诊断：欠拟合[/color]" % Palette.HEX_GOLD
		elif te_mse > tr_mse * 3.0 + 0.05:
			diag_msg = "[color=%s]诊断：过拟合！[/color]" % Palette.HEX_CORAL
		else:
			diag_msg = "[color=%s]诊断：泛化良好[/color]" % Palette.HEX_EMERALD

	_metrics_rtl.text = (
		"[color=%s]训练 MSE:[/color] %.4f\n" +
		"[color=%s]测试 MSE:[/color] %.4f\n" +
		"[color=%s]权重范数 ‖w‖₂:[/color] %.3f\n%s"
	) % [
		Palette.HEX_CYAN, tr_mse,
		Palette.HEX_CORAL, te_mse,
		Palette.HEX_GOLD, w_norm,
		diag_msg
	]

	if _degree == 1 and _coeffs.size() >= 2:
		var w_val := float(_coeffs[1])
		var b_val := float(_coeffs[0])
		emit_formula(
			"线性回归 + L2 正则",
			[
				{"key": "yhat", "text": "ŷ", "color": Palette.HEX_CYAN},
				{"key": "", "text": " = ", "color": Palette.HEX_TEXT},
				{"key": "w", "text": "w", "color": Palette.HEX_CYAN},
				{"key": "", "text": "·x + ", "color": Palette.HEX_TEXT},
				{"key": "b", "text": "b", "color": Palette.HEX_GOLD},
				{"key": "", "text": "  |  ", "color": Palette.HEX_MUTED},
				{"key": "loss", "text": "L", "color": Palette.HEX_CORAL},
				{"key": "", "text": " = (1/N)Σ(ŷ-y)² + ", "color": Palette.HEX_TEXT},
				{"key": "lambda", "text": "λ", "color": Palette.HEX_EMERALD},
				{"key": "w", "text": "w²", "color": Palette.HEX_CYAN}
			],
			"[color=%s]w=%.2f[/color]  [color=%s]b=%.2f[/color]  [color=%s]λ=%.4f[/color]  [color=%s]Train=%.4f[/color]  [color=%s]Test=%.4f[/color]" % [
				Palette.HEX_CYAN, w_val, Palette.HEX_GOLD, b_val, Palette.HEX_EMERALD, _lambda_reg,
				Palette.HEX_CYAN, tr_mse, Palette.HEX_CORAL, te_mse
			],
			"最小二乘让误差方块总面积最小；正则项 λw² 抑制权重过大。",
			"用直线 ŷ = wx + b 预测数据，通过最小化均方误差与 L2 惩罚项求出最优斜率和截距。",
			"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]ŷ[/b][/color]（预测值）：模型针对输入 x 给出的预测输出。\n• [color=#38BDF8][b]w[/b][/color]（斜率/权重）：x 每增加 1 单位，预测值变化多少。\n• [color=#FBBF24][b]b[/b][/color]（截距/偏置）：当 x=0 时的基准高度。\n• [color=#FB7185][b](1/N)Σ(ŷ-y)²[/b][/color]（均方误差 MSE）：所有训练点上红色误差方块面积的平均值。\n• [color=#34D399][b]λw²[/b][/color]（L2 正则项）：惩罚过大的斜率 w；λ 越大，模型越倾向于平缓的直线。\n\n[b][color=#FBBF24]二、为什么误差要平方？[/color][/b]\n平方不仅让正负误差不会互相抵消，还让远离直线的点受到更严厉的惩罚，且处处可导、存在唯一解析解。"
		)
	else:
		emit_formula(
			"多项式回归 + L2 正则 · d = %d" % _degree,
			[
				{"key": "yhat", "text": "ŷ", "color": Palette.HEX_VIOLET},
				{"key": "", "text": " = Σ", "color": Palette.HEX_TEXT},
				{"key": "w", "text": "wₖ", "color": Palette.HEX_CYAN},
				{"key": "", "text": "xᵏ  |  ", "color": Palette.HEX_TEXT},
				{"key": "loss", "text": "L", "color": Palette.HEX_CORAL},
				{"key": "", "text": " = (1/N)Σ(ŷ-y)² + ", "color": Palette.HEX_TEXT},
				{"key": "lambda", "text": "λ", "color": Palette.HEX_EMERALD},
				{"key": "", "text": "‖", "color": Palette.HEX_TEXT},
				{"key": "w", "text": "w", "color": Palette.HEX_CYAN},
				{"key": "", "text": "‖²", "color": Palette.HEX_TEXT}
			],
			"[color=%s]d=%d[/color]  [color=%s]λ=%.4f[/color]  [color=%s]‖w‖₂=%.2f[/color]  [color=%s]Train=%.4f[/color]  [color=%s]Test=%.4f[/color]" % [
				Palette.HEX_VIOLET, _degree, Palette.HEX_EMERALD, _lambda_reg,
				Palette.HEX_GOLD, w_norm, Palette.HEX_CYAN, tr_mse, Palette.HEX_CORAL, te_mse
			],
			"高阶曲线靠极大系数强穿训练点；增大 λ 压缩 ‖w‖₂ 可显著改善泛化。",
			"把 x 展开为 1, x, x²…xᵈ 拟合曲线，再靠 λ‖w‖² 锁住高次项系数防止过拟合。",
			"[b][color=#A78BFA]一、逐符号拆解[/color][/b]\n• [color=#A78BFA][b]Σ wₖ xᵏ[/b][/color]：多项式模型 w₀ + w₁x + w₂x² + … + w_d xᵈ，阶数 d 越高，曲线能拐的弯越多。\n• [color=#FB7185][b](1/N)Σ(ŷ-y)²[/b][/color]：训练集均方误差，只衡量「见过的点」贴得有多近。\n• [color=#34D399][b]λ‖w‖²[/b][/color]：‖w‖² = w₁² + w₂² + … + w_d² 是所有高次系数的平方和（不含偏置 w₀）。\n\n[b][color=#FBBF24]二、为什么叫岭回归（Ridge）？[/color][/b]\n在正规方程 (XᵀX + λI)w = Xᵀy 中，加上 λI 就像给矩阵对角线垫高一道「山脊」，既防止高阶病态矩阵数值爆炸，又把过拟合曲线拉回平滑。"
		)


func _math_to_px(p: Vector2) -> Vector2:
	var sz := _canvas.size
	var pad := 40.0
	var w := maxf(sz.x - pad * 2.0, 10.0)
	var h := maxf(sz.y - pad * 2.0, 10.0)
	var u := (p.x - X_MIN) / (X_MAX - X_MIN)
	var v := 1.0 - (p.y - Y_MIN) / (Y_MAX - Y_MIN)
	return Vector2(pad + u * w, pad + v * h)


func _px_to_math(px: Vector2) -> Vector2:
	var sz := _canvas.size
	var pad := 40.0
	var w := maxf(sz.x - pad * 2.0, 10.0)
	var h := maxf(sz.y - pad * 2.0, 10.0)
	var u := clampf((px.x - pad) / w, 0.0, 1.0)
	var v := clampf((px.y - pad) / h, 0.0, 1.0)
	return Vector2(lerpf(X_MIN, X_MAX, u), lerpf(Y_MAX, Y_MIN, v))


func _find_hit(px: Vector2) -> Dictionary:
	var best_dist := 18.0
	var best_idx := -1
	var best_test := false
	for i in range(_train_pts.size()):
		var d := _math_to_px(_train_pts[i]).distance_to(px)
		if d < best_dist:
			best_dist = d
			best_idx = i
			best_test = false
	if _show_test:
		for i in range(_test_pts.size()):
			var d := _math_to_px(_test_pts[i]).distance_to(px)
			if d < best_dist:
				best_dist = d
				best_idx = i
				best_test = true
	return {"idx": best_idx, "is_test": best_test}


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		var hit := _find_hit(mb.position)
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed:
				if int(hit["idx"]) >= 0:
					_drag_idx = int(hit["idx"])
					_drag_is_test = bool(hit["is_test"])
				else:
					var mp := _px_to_math(mb.position)
					if _add_as_test or mb.shift_pressed:
						_test_pts.append(mp)
						_drag_idx = _test_pts.size() - 1
						_drag_is_test = true
					else:
						_train_pts.append(mp)
						_drag_idx = _train_pts.size() - 1
						_drag_is_test = false
					if not _manual_linear:
						_solve_and_snap()
					else:
						_update_metrics_and_formula()
						_canvas.queue_redraw()
					pulse_symbol("loss", 0.5)
			else:
				_drag_idx = -1
		elif mb.button_index == MOUSE_BUTTON_RIGHT and mb.pressed:
			if int(hit["idx"]) >= 0:
				if bool(hit["is_test"]):
					_test_pts.remove_at(int(hit["idx"]))
				elif _train_pts.size() > 2:
					_train_pts.remove_at(int(hit["idx"]))
				if not _manual_linear:
					_solve_and_snap()
				else:
					_update_metrics_and_formula()
					_canvas.queue_redraw()
	elif event is InputEventMouseMotion:
		var mm: InputEventMouseMotion = event
		if _drag_idx >= 0:
			var mp := _px_to_math(mm.position)
			if _drag_is_test and _drag_idx < _test_pts.size():
				_test_pts[_drag_idx] = mp
			elif not _drag_is_test and _drag_idx < _train_pts.size():
				_train_pts[_drag_idx] = mp
			if not _manual_linear:
				_solve_and_snap()
			else:
				_update_metrics_and_formula()
				_canvas.queue_redraw()
			pulse_symbol("loss", 0.35)
		else:
			var hit := _find_hit(mm.position)
			if int(hit["idx"]) != _hover_idx or bool(hit["is_test"]) != _hover_is_test:
				_hover_idx = int(hit["idx"])
				_hover_is_test = bool(hit["is_test"])
				_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40.0 or sz.y < 40.0:
		return

	for gx: float in [-1.0, -0.5, 0.0, 0.5, 1.0]:
		var p_top := _math_to_px(Vector2(gx, Y_MAX))
		var p_bot := _math_to_px(Vector2(gx, Y_MIN))
		var col := Palette.AXIS_COLOR if is_zero_approx(gx) else Palette.GRID_DIM
		_canvas.draw_line(p_top, p_bot, col, 1.8 if is_zero_approx(gx) else 1.0, true)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(p_bot.x - 12.0, p_bot.y + 16.0), "%.1f" % gx, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_DIM)

	for gy: float in [-1.0, -0.5, 0.0, 0.5, 1.0]:
		var p_l := _math_to_px(Vector2(X_MIN, gy))
		var p_r := _math_to_px(Vector2(X_MAX, gy))
		var col := Palette.AXIS_COLOR if is_zero_approx(gy) else Palette.GRID_DIM
		_canvas.draw_line(p_l, p_r, col, 1.8 if is_zero_approx(gy) else 1.0, true)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(6.0, p_l.y + 4.0), "%.1f" % gy, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_DIM)

	var x_end := _math_to_px(Vector2(X_MAX, 0.0))
	var y_top := _math_to_px(Vector2(0.0, Y_MAX))
	Palette.draw_text(_canvas, Palette.font_math, Vector2(x_end.x - 20.0, x_end.y - 8.0), "x", HORIZONTAL_ALIGNMENT_LEFT, -1, 15, Palette.TEXT_MUTED)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(y_top.x + 10.0, y_top.y + 14.0), "y", HORIZONTAL_ALIGNMENT_LEFT, -1, 15, Palette.TEXT_MUTED)

	if _show_truth:
		var steps := 110
		for i in range(0, steps, 2):
			var x0 := lerpf(X_MIN, X_MAX, float(i) / float(steps))
			var x1 := lerpf(X_MIN, X_MAX, float(i + 1) / float(steps))
			_canvas.draw_line(_math_to_px(Vector2(x0, _eval_truth(x0))), _math_to_px(Vector2(x1, _eval_truth(x1))), Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.65), 2.0, true)

	for p in _train_pts:
		var y_hat := _eval_poly(p.x)
		var p_px := _math_to_px(p)
		var y_px := _math_to_px(Vector2(p.x, clampf(y_hat, Y_MIN - 0.5, Y_MAX + 0.5)))
		if _show_squares:
			var side := absf(y_px.y - p_px.y)
			var sq_rect := Rect2(Vector2(p_px.x, minf(p_px.y, y_px.y)), Vector2(side, side))
			_canvas.draw_rect(sq_rect, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.13), true)
			_canvas.draw_rect(sq_rect, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.45), false, 1.2)
		_canvas.draw_line(p_px, y_px, Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.85), 2.0, true)

	if _show_test:
		for p in _test_pts:
			var y_hat := _eval_poly(p.x)
			var p_px := _math_to_px(p)
			var y_px := _math_to_px(Vector2(p.x, clampf(y_hat, Y_MIN - 0.8, Y_MAX + 0.8)))
			_canvas.draw_line(p_px, y_px, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.55), 1.6, true)

	var curve_pts := PackedVector2Array()
	var segs := 180
	for i in range(segs + 1):
		var x := lerpf(X_MIN, X_MAX, float(i) / float(segs))
		var y := _eval_poly(x)
		if y >= Y_MIN - 0.6 and y <= Y_MAX + 0.6:
			curve_pts.append(_math_to_px(Vector2(x, y)))
		else:
			if curve_pts.size() >= 2:
				Palette.draw_glow_polyline(_canvas, curve_pts, Palette.CYAN if _degree == 1 else Palette.VIOLET, 3.0, 0.30)
			curve_pts.clear()
	if curve_pts.size() >= 2:
		Palette.draw_glow_polyline(_canvas, curve_pts, Palette.CYAN if _degree == 1 else Palette.VIOLET, 3.0, 0.30)

	for i in range(_train_pts.size()):
		var px := _math_to_px(_train_pts[i])
		var is_hl := (not _hover_is_test and _hover_idx == i) or (not _drag_is_test and _drag_idx == i)
		Palette.draw_glow_dot(_canvas, px, 8.0 if is_hl else 6.4, Palette.CYAN, Color.WHITE)

	if _show_test:
		for i in range(_test_pts.size()):
			var px := _math_to_px(_test_pts[i])
			var is_hl := (_hover_is_test and _hover_idx == i) or (_drag_is_test and _drag_idx == i)
			var r := 8.5 if is_hl else 6.8
			var poly := PackedVector2Array([
				px + Vector2(0, -r), px + Vector2(r, 0), px + Vector2(0, r), px + Vector2(-r, 0)
			])
			_canvas.draw_circle(px, r * 1.9, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.16))
			_canvas.draw_colored_polygon(poly, Palette.CORAL)
			_canvas.draw_polyline(PackedVector2Array([poly[0], poly[1], poly[2], poly[3], poly[0]]), Color.WHITE, 1.5, true)

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(46, 24), "● 训练集", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
	if _show_test:
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(126, 24), "◆ 测试集", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CORAL)
	if _show_truth:
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(206, 24), "--- 真实规律", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)
