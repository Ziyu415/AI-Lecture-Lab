extends LabBase
## Lab 1.3: Non-Linearity, Activation Functions & 2D Space Folding.
## Clean compact UI with '?' teaching badges on every concept and panel.

enum ActType { LINEAR, TANH, RELU, SIGMOID }

var _input_canvas: Control
var _fold_canvas: Control
var _act_curve_canvas: Control

var _dataset_opt: OptionButton
var _act_opt: OptionButton
var _morph_slider: HSlider
var _morph_lbl: Label
var _train_btn: Button
var _stats_rtl: RichTextLabel

var _dataset_idx: int = 1
var _act_type: int = ActType.TANH
var _morph_alpha: float = 0.0
var _morph_tween: Tween = null
var _training: bool = false
var _epoch: int = 0
var _last_loss: float = 0.693
var _last_acc: float = 0.5

var _samples: Array = []

const HEAT_RES := 88
var _heat_img: Image
var _heat_tex: ImageTexture

const H1 := 6
const H2 := 2
var _w1: Array = []
var _b1: PackedFloat64Array = PackedFloat64Array()
var _w2: Array = []
var _b2: PackedFloat64Array = PackedFloat64Array()
var _w3: PackedFloat64Array = PackedFloat64Array()
var _b3: float = 0.0

var _adam_m: Dictionary = {}
var _adam_v: Dictionary = {}
var _adam_t: int = 0

var _rng := RandomNumberGenerator.new()


func get_lab_id() -> String:
	return "lab_03"


func get_lab_title() -> String:
	return "1.3 激活函数 · 非线性与空间折叠"


func _ready() -> void:
	_heat_img = Image.create(HEAT_RES, HEAT_RES, false, Image.FORMAT_RGBA8)
	_heat_tex = ImageTexture.create_from_image(_heat_img)
	_build_ui()
	_load_dataset(1)
	_init_network(42)
	_refresh_all()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left Stage: Input Space + Decision Boundary ---
	var left_panel := PanelContainer.new()
	left_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	left_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.050, 0.068, 0.115, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(left_panel)

	var left_wrap := Control.new()
	left_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	left_panel.add_child(left_wrap)

	_input_canvas = Control.new()
	_input_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_input_canvas.clip_contents = true
	_input_canvas.draw.connect(_on_input_canvas_draw)
	left_wrap.add_child(_input_canvas)

	var in_help := HelpBadge.new(
		"原始输入空间与决策边界",
		"背景色表示网络预测属于青类/红类的概率，亮白线是 50% 分界线。",
		"[b][color=#38BDF8]如何解读热力图[/color][/b]\n• 青色越亮表示模型越确信该区域属于正类，珊瑚红越亮表示负类。\n• 白色高亮轮廓是概率 p=0.5 的决策边界。\n• 当使用「Linear 无激活」时，这条边界永远只能是一条笔直的线，无法圈住同心圆或 XOR。"
	)
	in_help.anchor_left = 1.0
	in_help.anchor_right = 1.0
	in_help.offset_left = -28
	in_help.offset_right = -6
	in_help.offset_top = 6
	in_help.offset_bottom = 28
	left_wrap.add_child(in_help)

	# --- Center Stage: Folded 2D Hidden Space (h1, h2) ---
	var mid_panel := PanelContainer.new()
	mid_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	mid_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	mid_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.050, 0.068, 0.115, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(mid_panel)

	var mid_wrap := Control.new()
	mid_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	mid_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	mid_panel.add_child(mid_wrap)

	_fold_canvas = Control.new()
	_fold_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_fold_canvas.clip_contents = true
	_fold_canvas.draw.connect(_on_fold_canvas_draw)
	mid_wrap.add_child(_fold_canvas)

	var fold_help := HelpBadge.new(
		"隐藏层特征空间折叠",
		"隐藏层像折纸一样弯曲原始坐标系，让最后一层只需画一条直线即可分类。",
		"[b][color=#A78BFA]深度学习最迷人的几何直觉[/color][/b]\n这个网络结构是 [b]2 → 6 → 2 → 1[/b]：\n1. 前两层（带激活函数 σ）把原本缠在一起的二维网格反复拉伸、弯曲、折叠，投影到新的二维特征空间 (h₁, h₂)。\n2. 在折叠完成的空间里，青点和红点已经被彻底推向两边，最终输出层只需要画[color=#FBBF24][b]一条普通直线[/b][/color]就能 100% 切分！\n\n按 [b]Space[/b] 可反复播放「展开 ↔ 折叠」动画。"
	)
	fold_help.anchor_left = 1.0
	fold_help.anchor_right = 1.0
	fold_help.offset_left = -28
	fold_help.offset_right = -6
	fold_help.offset_top = 6
	fold_help.offset_bottom = 28
	mid_wrap.add_child(fold_help)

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
		"二分类数据分布", Palette.CYAN,
		"线性不可分数据集",
		"XOR、同心圆与双月牙都无法在原始平面中用一条直线分开。",
		"这三组经典数据集专门用来检验网络的非线性表达能力：\n• [b]① XOR 异或[/b]：对角同类，曾导致早期单层感知机陷入 AI 寒冬。\n• [b]② 同心圆环[/b]：内圈正类被外圈负类完全包围。\n• [b]③ 双月牙[/b]：两弯月牙互相咬合，需要弯曲解缠。"
	))

	_dataset_opt = Palette.make_option_button()
	_dataset_opt.add_item("① XOR 异或四角", 0)
	_dataset_opt.add_item("② 同心圆环", 1)
	_dataset_opt.add_item("③ 双月牙交错", 2)
	_dataset_opt.select(1)
	_dataset_opt.item_selected.connect(func(idx: int) -> void:
		_load_dataset(idx)
		_init_network(42 + idx * 7)
		_set_morph(0.0)
		_refresh_all()
	)
	svb.add_child(_dataset_opt)

	svb.add_child(Palette.make_section_header(
		"激活函数 σ(z)", Palette.VIOLET,
		"激活函数为什么不可或缺？",
		"没有非线性激活，再多层矩阵乘法也等价于单层线性变换。",
		"[b][color=#FB7185]Linear（无激活）[/color][/b]：σ(z)=z。多层叠加 W₂(W₁x)=(W₂W₁)x 退化为一层直线，永远无法弯曲网格。\n\n[b][color=#FBBF24]Tanh[/color][/b]：输出在 (-1, 1)，像光滑橡皮膜一样连续弯曲空间。\n[b][color=#38BDF8]ReLU[/color][/b]：max(0, z)，把负半轴直接折平为 0，像折纸一样制造清晰折痕，且正半轴导数恒为 1、不易梯度消失。\n[b][color=#34D399]Sigmoid[/color][/b]：压到 (0, 1)，两端导数接近 0，深层容易梯度消失。"
	))

	_act_opt = Palette.make_option_button()
	_act_opt.add_item("Linear · 无激活", ActType.LINEAR)
	_act_opt.add_item("Tanh · 双曲正切", ActType.TANH)
	_act_opt.add_item("ReLU · 分段线性", ActType.RELU)
	_act_opt.add_item("Sigmoid · S型函数", ActType.SIGMOID)
	_act_opt.select(ActType.TANH)
	_act_opt.item_selected.connect(func(idx: int) -> void:
		_act_type = idx
		_init_network(42 + _dataset_idx * 7)
		pulse_symbol("sigma", 0.9)
		_refresh_all()
	)
	svb.add_child(_act_opt)

	var curve_panel := PanelContainer.new()
	curve_panel.custom_minimum_size = Vector2(0, 100)
	curve_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.045, 0.062, 0.105, 0.95), Color(0.22, 0.30, 0.46, 0.8), 8, 1
	))
	svb.add_child(curve_panel)

	_act_curve_canvas = Control.new()
	_act_curve_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_act_curve_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_act_curve_canvas.draw.connect(_on_act_curve_draw)
	curve_panel.add_child(_act_curve_canvas)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("训练与折叠控制", Palette.GOLD))

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	svb.add_child(btn_row)

	_train_btn = Button.new()
	_train_btn.text = "▶ 训练"
	_train_btn.toggle_mode = true
	_train_btn.focus_mode = Control.FOCUS_NONE
	_train_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_train_btn.toggled.connect(func(v: bool) -> void:
		_training = v
		_train_btn.text = "⏸ 暂停" if v else "▶ 训练"
	)
	btn_row.add_child(_train_btn)

	var fast_btn := Button.new()
	fast_btn.text = "速训 150 步"
	fast_btn.focus_mode = Control.FOCUS_NONE
	fast_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	fast_btn.pressed.connect(func() -> void:
		_train_epochs(150)
		_refresh_all()
		_animate_morph_to(1.0)
	)
	btn_row.add_child(fast_btn)

	var m_hdr := Palette.make_param_header(
		"空间折叠 α", Palette.GOLD,
		"空间折叠插值进度 α",
		"α=0% 为原始平面，α=100% 为隐藏层映射后的特征平面 (h₁, h₂)。",
		"拖动滑块或按 Space，将每个点从原始坐标 x 平滑插值到隐藏层输出 h，直观展示非线性变换如何把两类样本彻底分开。"
	)
	svb.add_child(m_hdr["row"])
	_morph_lbl = m_hdr["value_label"]
	_morph_lbl.text = "0%"

	_morph_slider = HSlider.new()
	_morph_slider.min_value = 0.0
	_morph_slider.max_value = 1.0
	_morph_slider.step = 0.01
	_morph_slider.value = 0.0
	_morph_slider.value_changed.connect(func(v: float) -> void:
		_morph_alpha = v
		_morph_lbl.text = "%d%%" % int(round(v * 100.0))
		pulse_symbol("h", 0.45)
		_fold_canvas.queue_redraw()
	)
	svb.add_child(_morph_slider)

	var fold_btn := Button.new()
	fold_btn.text = "播放折叠 / 展开动画"
	fold_btn.focus_mode = Control.FOCUS_NONE
	fold_btn.pressed.connect(step_forward)
	svb.add_child(fold_btn)

	svb.add_child(HSeparator.new())
	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 13)
	svb.add_child(_stats_rtl)


func _load_dataset(idx: int) -> void:
	_dataset_idx = idx
	_samples.clear()
	_rng.seed = 100 + idx * 31

	if idx == 0:
		for qx: float in [-1.0, 1.0]:
			for qy: float in [-1.0, 1.0]:
				var label: float = 1.0 if (qx * qy > 0.0) else 0.0
				for _i in range(14):
					var px: float = qx * _rng.randf_range(0.28, 0.88)
					var py: float = qy * _rng.randf_range(0.28, 0.88)
					_samples.append({"p": Vector2(px, py), "y": label})
	elif idx == 1:
		for i in range(28):
			var ang := float(i) / 28.0 * TAU + _rng.randf_range(-0.1, 0.1)
			var r := _rng.randf_range(0.08, 0.34)
			_samples.append({"p": Vector2(cos(ang) * r, sin(ang) * r), "y": 1.0})
		for i in range(36):
			var ang := float(i) / 36.0 * TAU + _rng.randf_range(-0.08, 0.08)
			var r := _rng.randf_range(0.68, 0.92)
			_samples.append({"p": Vector2(cos(ang) * r, sin(ang) * r), "y": 0.0})
	else:
		for i in range(30):
			var t := float(i) / 29.0 * PI
			var x := cos(t) * 0.62 - 0.25 + _rng.randf_range(-0.06, 0.06)
			var y := sin(t) * 0.62 - 0.12 + _rng.randf_range(-0.06, 0.06)
			_samples.append({"p": Vector2(x, y), "y": 1.0})
		for i in range(30):
			var t := float(i) / 29.0 * PI
			var x := 0.25 - cos(t) * 0.62 + _rng.randf_range(-0.06, 0.06)
			var y := 0.12 - sin(t) * 0.62 + _rng.randf_range(-0.06, 0.06)
			_samples.append({"p": Vector2(x, y), "y": 0.0})


func _init_network(seed_val: int) -> void:
	_rng.seed = seed_val
	_training = false
	if _train_btn != null:
		_train_btn.set_pressed_no_signal(false)
		_train_btn.text = "▶ 训练"
	_epoch = 0
	_adam_m.clear()
	_adam_v.clear()
	_adam_t = 0

	_w1.clear()
	_b1.resize(H1)
	for j in range(H1):
		_w1.append(PackedFloat64Array([_rng.randfn(0.0, 0.9), _rng.randfn(0.0, 0.9)]))
		_b1[j] = _rng.randfn(0.0, 0.25)

	_w2.clear()
	_b2.resize(H2)
	for k in range(H2):
		var row := PackedFloat64Array()
		row.resize(H1)
		for j in range(H1):
			row[j] = _rng.randfn(0.0, 0.65)
		_w2.append(row)
		_b2[k] = _rng.randfn(0.0, 0.15)

	_w3.resize(H2)
	for k in range(H2):
		_w3[k] = _rng.randfn(0.0, 0.8)
	_b3 = 0.0


func reset_lab() -> void:
	_init_network(42 + _dataset_idx * 7)
	_set_morph(0.0)
	_refresh_all()


func step_forward() -> void:
	if _epoch < 30:
		_train_epochs(150)
		_refresh_all()
		_animate_morph_to(1.0)
	else:
		_animate_morph_to(0.0 if _morph_alpha > 0.5 else 1.0)


func _set_morph(val: float) -> void:
	_morph_alpha = clampf(val, 0.0, 1.0)
	if _morph_slider != null:
		_morph_slider.set_value_no_signal(_morph_alpha)
		_morph_lbl.text = "%d%%" % int(round(_morph_alpha * 100.0))


func _animate_morph_to(target: float) -> void:
	if _morph_tween != null and _morph_tween.is_valid():
		_morph_tween.kill()
	_morph_tween = create_tween()
	_morph_tween.tween_method(func(v: float) -> void:
		_set_morph(v)
		_fold_canvas.queue_redraw()
	, _morph_alpha, target, 1.05).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_IN_OUT)
	pulse_symbol("sigma", 1.0)
	pulse_symbol("h", 1.0)


func _act(z: float) -> float:
	match _act_type:
		ActType.LINEAR: return z
		ActType.TANH: return tanh(z)
		ActType.RELU: return maxf(0.0, z)
		ActType.SIGMOID: return 1.0 / (1.0 + exp(-clampf(z, -16.0, 16.0)))
	return z


func _act_deriv(z: float, a: float) -> float:
	match _act_type:
		ActType.LINEAR: return 1.0
		ActType.TANH: return 1.0 - a * a
		ActType.RELU: return 1.0 if z > 0.0 else 0.0
		ActType.SIGMOID: return a * (1.0 - a)
	return 1.0


func _sigmoid(z: float) -> float:
	return 1.0 / (1.0 + exp(-clampf(z, -18.0, 18.0)))


func _forward(x: Vector2) -> Dictionary:
	var z1 := PackedFloat64Array()
	var a1 := PackedFloat64Array()
	z1.resize(H1)
	a1.resize(H1)
	for j in range(H1):
		var row: PackedFloat64Array = _w1[j]
		var s := float(row[0]) * x.x + float(row[1]) * x.y + float(_b1[j])
		z1[j] = s
		a1[j] = _act(s)

	var z2 := PackedFloat64Array()
	var a2 := PackedFloat64Array()
	z2.resize(H2)
	a2.resize(H2)
	for k in range(H2):
		var row: PackedFloat64Array = _w2[k]
		var s := float(_b2[k])
		for j in range(H1):
			s += float(row[j]) * float(a1[j])
		z2[k] = s
		a2[k] = _act(s)

	var z3 := float(_w3[0]) * float(a2[0]) + float(_w3[1]) * float(a2[1]) + _b3
	return {"z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3, "p": _sigmoid(z3)}


func _adam_step(key: String, val: float, grad: float, lr: float) -> float:
	var m := 0.9 * float(_adam_m.get(key, 0.0)) + 0.1 * grad
	var v := 0.999 * float(_adam_v.get(key, 0.0)) + 0.001 * grad * grad
	_adam_m[key] = m
	_adam_v[key] = v
	var mh := m / (1.0 - pow(0.9, float(_adam_t)))
	var vh := v / (1.0 - pow(0.999, float(_adam_t)))
	return val - lr * mh / (sqrt(vh) + 1e-8)


func _train_epochs(count: int) -> void:
	var n := float(_samples.size())
	var lr := 0.045
	for _e in range(count):
		_epoch += 1
		_adam_t += 1

		var gw1: Array = []
		var gb1 := PackedFloat64Array()
		gb1.resize(H1)
		for _j in range(H1):
			gw1.append(PackedFloat64Array([0.0, 0.0]))
		var gw2: Array = []
		var gb2 := PackedFloat64Array()
		gb2.resize(H2)
		for _k in range(H2):
			var r := PackedFloat64Array()
			r.resize(H1)
			gw2.append(r)
		var gw3 := PackedFloat64Array([0.0, 0.0])
		var gb3 := 0.0

		for sample in _samples:
			var x: Vector2 = sample["p"]
			var y: float = float(sample["y"])
			var fwd := _forward(x)
			var z1: PackedFloat64Array = fwd["z1"]
			var a1: PackedFloat64Array = fwd["a1"]
			var z2: PackedFloat64Array = fwd["z2"]
			var a2: PackedFloat64Array = fwd["a2"]
			var p: float = float(fwd["p"])

			var dz3 := (p - y) / n
			gw3[0] += dz3 * float(a2[0])
			gw3[1] += dz3 * float(a2[1])
			gb3 += dz3

			var dz2 := PackedFloat64Array([0.0, 0.0])
			for k in range(H2):
				dz2[k] = dz3 * float(_w3[k]) * _act_deriv(float(z2[k]), float(a2[k]))
				gb2[k] += dz2[k]
				var gr2: PackedFloat64Array = gw2[k]
				for j in range(H1):
					gr2[j] += dz2[k] * float(a1[j])
				gw2[k] = gr2

			for j in range(H1):
				var da1 := 0.0
				for k in range(H2):
					da1 += dz2[k] * float((_w2[k] as PackedFloat64Array)[j])
				var dz1 := da1 * _act_deriv(float(z1[j]), float(a1[j]))
				gb1[j] += dz1
				var gr1: PackedFloat64Array = gw1[j]
				gr1[0] += dz1 * x.x
				gr1[1] += dz1 * x.y
				gw1[j] = gr1

		var wd := 0.0008
		for j in range(H1):
			var row: PackedFloat64Array = _w1[j]
			var grow: PackedFloat64Array = gw1[j]
			row[0] = _adam_step("w1_%d_0" % j, float(row[0]), float(grow[0]) + wd * float(row[0]), lr)
			row[1] = _adam_step("w1_%d_1" % j, float(row[1]), float(grow[1]) + wd * float(row[1]), lr)
			_w1[j] = row
			_b1[j] = _adam_step("b1_%d" % j, float(_b1[j]), float(gb1[j]), lr)
		for k in range(H2):
			var row: PackedFloat64Array = _w2[k]
			var grow: PackedFloat64Array = gw2[k]
			for j in range(H1):
				row[j] = _adam_step("w2_%d_%d" % [k, j], float(row[j]), float(grow[j]) + wd * float(row[j]), lr)
			_w2[k] = row
			_b2[k] = _adam_step("b2_%d" % k, float(_b2[k]), float(gb2[k]), lr)
		for k in range(H2):
			_w3[k] = _adam_step("w3_%d" % k, float(_w3[k]), float(gw3[k]) + wd * float(_w3[k]), lr)
		_b3 = _adam_step("b3", _b3, gb3, lr)


func _process(_delta: float) -> void:
	if not _training:
		return
	_train_epochs(4)
	_refresh_all()
	if _epoch >= 360 or (_last_acc >= 0.999 and _last_loss < 0.03):
		_training = false
		_train_btn.set_pressed_no_signal(false)
		_train_btn.text = "▶ 训练"


func _refresh_all() -> void:
	var loss_sum := 0.0
	var correct := 0
	for s in _samples:
		var p: float = float(_forward(s["p"])["p"])
		var y: float = float(s["y"])
		var cp := clampf(p, 1e-6, 1.0 - 1e-6)
		loss_sum += -(y * log(cp) + (1.0 - y) * log(1.0 - cp))
		if (p >= 0.5 and y >= 0.5) or (p < 0.5 and y < 0.5):
			correct += 1
	_last_loss = loss_sum / float(maxi(_samples.size(), 1))
	_last_acc = float(correct) / float(maxi(_samples.size(), 1))

	# Luminous modern probability contour field (vivid teal-cyan vs vibrant rose-magenta + glowing gold-white decision line)
	var c_mid := Color("#161D33")
	var c_pos_mid := Color("#0B5E8A")
	var c_pos_hi := Color("#12C2E9")
	var c_neg_mid := Color("#7A2352")
	var c_neg_hi := Color("#F64F79")
	var c_boundary := Color("#FFF6D6")

	for iy in range(HEAT_RES):
		var y_val := lerpf(1.15, -1.15, (float(iy) + 0.5) / float(HEAT_RES))
		for ix in range(HEAT_RES):
			var x_val := lerpf(-1.15, 1.15, (float(ix) + 0.5) / float(HEAT_RES))
			var p: float = float(_forward(Vector2(x_val, y_val))["p"])
			var col: Color
			if p >= 0.5:
				var t := pow(clampf((p - 0.5) * 2.0, 0.0, 1.0), 0.72)
				col = c_mid.lerp(c_pos_mid, minf(t * 1.4, 1.0)).lerp(c_pos_hi, clampf((t - 0.25) * 1.15, 0.0, 1.0))
			else:
				var t := pow(clampf((0.5 - p) * 2.0, 0.0, 1.0), 0.72)
				col = c_mid.lerp(c_neg_mid, minf(t * 1.4, 1.0)).lerp(c_neg_hi, clampf((t - 0.25) * 1.15, 0.0, 1.0))

			# Delicate iso-probability contour lines at 0.2 / 0.35 / 0.65 / 0.8
			var ring := 0.0
			for lvl: float in [0.15, 0.32, 0.68, 0.85]:
				ring = maxf(ring, exp(-pow((p - lvl) * 44.0, 2.0)))
			col = col.lerp(Color(1.0, 1.0, 1.0, 1.0), ring * 0.22)

			# Razor-sharp luminous decision boundary at p = 0.5
			var edge_glow := exp(-pow((p - 0.5) * 16.0, 2.0))
			var edge_core := exp(-pow((p - 0.5) * 48.0, 2.0))
			col = col.lerp(Palette.GOLD, edge_glow * 0.42)
			col = col.lerp(c_boundary, edge_core * 0.95)
			col.a = 0.96
			_heat_img.set_pixel(ix, iy, col)
	_heat_tex.update(_heat_img)

	_update_stats_and_formula()
	_input_canvas.queue_redraw()
	_fold_canvas.queue_redraw()
	_act_curve_canvas.queue_redraw()


func _act_name() -> String:
	match _act_type:
		ActType.LINEAR: return "Linear"
		ActType.TANH: return "tanh(z)"
		ActType.RELU: return "ReLU(z)"
		ActType.SIGMOID: return "sigmoid(z)"
	return ""


func _update_stats_and_formula() -> void:
	var note := ""
	if _act_type == ActType.LINEAR:
		note = "[color=%s]线性退化：边界无法弯曲[/color]" % Palette.HEX_CORAL
	elif _last_acc >= 0.95:
		note = "[color=%s]已收敛，可播放空间折叠[/color]" % Palette.HEX_EMERALD
	else:
		note = "[color=%s]点击「速训 150 步」观察[/color]" % Palette.HEX_GOLD

	_stats_rtl.text = (
		"[color=%s]Epoch:[/color] %d\n" +
		"[color=%s]交叉熵 Loss:[/color] %.4f\n" +
		"[color=%s]分类准确率:[/color] %.1f%%\n%s"
	) % [
		Palette.HEX_TEXT, _epoch,
		Palette.HEX_CORAL, _last_loss,
		Palette.HEX_EMERALD if _last_acc >= 0.92 else Palette.HEX_GOLD, _last_acc * 100.0,
		note
	]

	emit_formula(
		"非线性特征变换 · 空间折叠",
		[
			{"key": "h", "text": "h", "color": Palette.HEX_VIOLET},
			{"key": "", "text": " = ", "color": Palette.HEX_TEXT},
			{"key": "sigma", "text": "σ", "color": Palette.HEX_GOLD},
			{"key": "", "text": "(W₂·", "color": Palette.HEX_TEXT},
			{"key": "sigma", "text": "σ", "color": Palette.HEX_GOLD},
			{"key": "", "text": "(W₁x+b₁)+b₂)  →  ", "color": Palette.HEX_TEXT},
			{"key": "out", "text": "ŷ = Sigmoid(wᵀh+b)", "color": Palette.HEX_CYAN}
		],
		"[color=%s]σ=%s[/color]  [color=%s]Epoch=%d[/color]  [color=%s]Acc=%.1f%%[/color]  [color=%s]α=%d%%[/color]" % [
			Palette.HEX_GOLD, _act_name(), Palette.HEX_TEXT, _epoch,
			Palette.HEX_EMERALD, _last_acc * 100.0, Palette.HEX_VIOLET, int(round(_morph_alpha * 100.0))
		],
		"隐藏层借助非线性激活折叠空间，使最后一层只需一条直线即可分类。",
		"逐层「线性矩阵乘法 + 非线性挤压 σ」把原始输入 x 变成线性可分的新表示 h。",
		"[b][color=#A78BFA]一、逐符号拆解[/color][/b]\n• [b]W₁x + b₁[/b]：第一层线性变换，对输入平面做旋转、缩放与平移。\n• [color=#FBBF24][b]σ(·)[/b][/color]（非线性激活函数）：对每个坐标分量单独做非线性“挤压/折弯”（如 Tanh、ReLU），这是打破线性坍缩的唯一关键！\n• [color=#A78BFA][b]h[/b][/color]：经过两层变换后的隐藏特征向量 (h₁, h₂)，即右侧折叠画布上的新坐标。\n• [color=#38BDF8][b]ŷ = Sigmoid(wᵀh + b)[/b][/color]：输出层是一个普通的线性分类器（在 h 空间里是一条笔直的线），Sigmoid 把得分映射为 0~1 的概率。\n\n[b][color=#FB7185]二、反证：去掉 σ 会怎样？[/color][/b]\n若 σ(z)=z，则 h = W₂(W₁x+b₁)+b₂ = (W₂W₁)x + (W₂b₁+b₂)，两层直接合并成单层线性，深度彻底失效！"
	)


func _on_input_canvas_draw() -> void:
	var sz := _input_canvas.size
	if sz.x < 40.0 or sz.y < 40.0:
		return
	var pad := 26.0
	var side := minf(sz.x - pad * 2.0, sz.y - pad * 2.0 - 20.0)
	var origin := Vector2((sz.x - side) * 0.5, pad + 18.0 + (sz.y - pad * 2.0 - 20.0 - side) * 0.5)
	var rect := Rect2(origin, Vector2(side, side))

	Palette.draw_text(_input_canvas, Palette.font_bold, Vector2(12, 22), "① 原始输入空间 (x₁, x₂)", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
	_input_canvas.draw_texture_rect(_heat_tex, rect, false)
	_input_canvas.draw_rect(rect, Palette.PANEL_BORDER, false, 1.5)

	var to_px := func(p: Vector2) -> Vector2:
		return origin + Vector2((p.x + 1.15) / 2.30 * side, (1.0 - (p.y + 1.15) / 2.30) * side)

	_input_canvas.draw_line(to_px.call(Vector2(-1.15, 0.0)), to_px.call(Vector2(1.15, 0.0)), Color(1, 1, 1, 0.25), 1.0)
	_input_canvas.draw_line(to_px.call(Vector2(0.0, -1.15)), to_px.call(Vector2(0.0, 1.15)), Color(1, 1, 1, 0.25), 1.0)

	for s in _samples:
		var pos: Vector2 = to_px.call(s["p"])
		var col := Color("#7DF9FF") if float(s["y"]) >= 0.5 else Color("#FF7AA2")
		_input_canvas.draw_circle(pos, 7.2, Color(0.04, 0.06, 0.12, 0.85))
		Palette.draw_glow_dot(_input_canvas, pos, 5.2, col, Color.WHITE)


func _on_fold_canvas_draw() -> void:
	var sz := _fold_canvas.size
	if sz.x < 40.0 or sz.y < 40.0:
		return
	var pad := 26.0
	var side := minf(sz.x - pad * 2.0, sz.y - pad * 2.0 - 20.0)
	var origin := Vector2((sz.x - side) * 0.5, pad + 18.0 + (sz.y - pad * 2.0 - 20.0 - side) * 0.5)

	Palette.draw_text(_fold_canvas, Palette.font_bold, Vector2(12, 22), "② 隐藏特征空间 (h₁, h₂) · %d%%" % int(round(_morph_alpha * 100.0)), HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.VIOLET)

	var h_min := Vector2(INF, INF)
	var h_max := Vector2(-INF, -INF)
	var sample_h: Array[Vector2] = []
	for s in _samples:
		var a2: PackedFloat64Array = _forward(s["p"])["a2"]
		var hv := Vector2(float(a2[0]), float(a2[1]))
		sample_h.append(hv)
		h_min.x = minf(h_min.x, hv.x)
		h_min.y = minf(h_min.y, hv.y)
		h_max.x = maxf(h_max.x, hv.x)
		h_max.y = maxf(h_max.y, hv.y)

	var h_center := (h_min + h_max) * 0.5
	var h_span := maxf(maxf(h_max.x - h_min.x, h_max.y - h_min.y), 0.25) * 0.62

	var norm_h := func(hv: Vector2) -> Vector2:
		return Vector2((hv.x - h_center.x) / h_span, (hv.y - h_center.y) / h_span)

	var map_point := func(orig: Vector2) -> Vector2:
		var a2: PackedFloat64Array = _forward(orig)["a2"]
		var target_n: Vector2 = norm_h.call(Vector2(float(a2[0]), float(a2[1])))
		var blended := orig.lerp(target_n, _morph_alpha)
		return origin + Vector2((blended.x + 1.25) / 2.50 * side, (1.0 - (blended.y + 1.25) / 2.50) * side)

	var grid_lines := 11
	var segs := 20
	for i in range(grid_lines):
		var u := lerpf(-1.05, 1.05, float(i) / float(grid_lines - 1))
		var col_h := Palette.VIOLET if i == 5 else Color(0.32, 0.48, 0.72, 0.42)
		var col_v := Palette.CYAN if i == 5 else Color(0.32, 0.48, 0.72, 0.42)
		var row_pts := PackedVector2Array()
		var col_pts := PackedVector2Array()
		for s in range(segs + 1):
			var v := lerpf(-1.05, 1.05, float(s) / float(segs))
			row_pts.append(map_point.call(Vector2(v, u)))
			col_pts.append(map_point.call(Vector2(u, v)))
		_fold_canvas.draw_polyline(row_pts, col_h, 2.0 if i == 5 else 1.2, true)
		_fold_canvas.draw_polyline(col_pts, col_v, 2.0 if i == 5 else 1.2, true)

	if _morph_alpha > 0.15:
		var w0 := float(_w3[0])
		var w1 := float(_w3[1])
		var wlen := sqrt(w0 * w0 + w1 * w1)
		if wlen > 1e-4:
			var nw0 := w0 * h_span
			var nw1 := w1 * h_span
			var nb := w0 * h_center.x + w1 * h_center.y + _b3
			var dir := Vector2(-nw1, nw0).normalized()
			var p_on_line := Vector2(-nw0, -nw1) * (nb / (nw0 * nw0 + nw1 * nw1))
			var to_px_n := func(nv: Vector2) -> Vector2:
				return origin + Vector2((nv.x + 1.25) / 2.50 * side, (1.0 - (nv.y + 1.25) / 2.50) * side)
			var line_col := Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, clampf((_morph_alpha - 0.15) * 1.35, 0.0, 1.0))
			Palette.draw_glow_line(_fold_canvas, to_px_n.call(p_on_line - dir * 3.0), to_px_n.call(p_on_line + dir * 3.0), line_col, 2.8, 0.35)
			if _morph_alpha > 0.7:
				Palette.draw_text(_fold_canvas, Palette.font_bold, Vector2(origin.x + 8, origin.y + side - 8), "★ 输出层直线分割线", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	for i in range(_samples.size()):
		var orig: Vector2 = _samples[i]["p"]
		var target_n: Vector2 = norm_h.call(sample_h[i])
		var blended := orig.lerp(target_n, _morph_alpha)
		var px := origin + Vector2((blended.x + 1.25) / 2.50 * side, (1.0 - (blended.y + 1.25) / 2.50) * side)
		var col := Palette.CYAN if float(_samples[i]["y"]) >= 0.5 else Palette.CORAL
		Palette.draw_glow_dot(_fold_canvas, px, 5.0, col, Color.WHITE)

	_fold_canvas.draw_rect(Rect2(origin, Vector2(side, side)), Palette.PANEL_BORDER, false, 1.5)


func _on_act_curve_draw() -> void:
	var sz := _act_curve_canvas.size
	if sz.x < 30.0 or sz.y < 30.0:
		return
	var pad := 14.0
	var w := sz.x - pad * 2.0
	var h := sz.y - pad * 2.0
	var to_px := func(zx: float, zy: float) -> Vector2:
		return Vector2(pad + (zx + 3.2) / 6.4 * w, pad + (1.0 - (zy + 1.5) / 3.2) * h)

	_act_curve_canvas.draw_line(to_px.call(-3.2, 0.0), to_px.call(3.2, 0.0), Palette.AXIS_COLOR, 1.0)
	_act_curve_canvas.draw_line(to_px.call(0.0, -1.5), to_px.call(0.0, 1.7), Palette.AXIS_COLOR, 1.0)

	var curve_pts := PackedVector2Array()
	var deriv_pts := PackedVector2Array()
	for i in range(65):
		var z := lerpf(-3.2, 3.2, float(i) / 64.0)
		var a := _act(z)
		var d := _act_deriv(z, a)
		curve_pts.append(to_px.call(z, clampf(a, -1.5, 1.7)))
		deriv_pts.append(to_px.call(z, clampf(d, -1.5, 1.7)))

	Palette.draw_glow_polyline(_act_curve_canvas, deriv_pts, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.72), 1.6, 0.15)
	Palette.draw_glow_polyline(_act_curve_canvas, curve_pts, Palette.GOLD, 2.4, 0.28)
	Palette.draw_text(_act_curve_canvas, Palette.font_bold, Vector2(6, 14), "σ(z)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	Palette.draw_text(_act_curve_canvas, Palette.font_bold, Vector2(40, 14), "σ'(z)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)
