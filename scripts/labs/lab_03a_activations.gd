extends LabBase
## Lab 1.3: Activation Functions Zoo — f(x), Exact Derivative f'(x), Tangent Slope
## & 10-Layer Backprop Gradient Survival Simulator (Sigmoid / Tanh / ReLU / LeakyReLU / GELU / SiLU)

enum ActKind { SIGMOID, TANH, RELU, LEAKY_RELU, GELU, SILU }

const ACTS_META: Array = [
	{
		"name": "① Sigmoid · 经典概率门控",
		"short": "Sigmoid",
		"col": Palette.CORAL,
		"era": "早期网络 / 二分类输出门",
		"pros": "输出严格落在 (0, 1)，天然可解释为概率与门控开关。",
		"cons": "最大导数仅 0.25，|x|>3 时严重饱和，深层连乘必然梯度消失。"
	},
	{
		"name": "② Tanh · 零中心双曲正切",
		"short": "Tanh",
		"col": Palette.VIOLET,
		"era": "经典 MLP / RNN 隐藏态",
		"pros": "输出 (-1, 1) 零中心对称，原点处最大导数达 1.0，收敛快于 Sigmoid。",
		"cons": "两端 |x|>2.5 依旧存在饱和区，深层网络仍易梯度消失。"
	},
	{
		"name": "③ ReLU · 深度学习革命",
		"short": "ReLU",
		"col": Palette.CYAN,
		"era": "CNN / ResNet / 经典视觉标配",
		"pros": "正半轴导数恒为 1.0，彻底解除正区间梯度饱和，计算极快且具稀疏性。",
		"cons": "负半轴导数恒为 0：一旦权重把输入推到 x<0，神经元可能永久「死亡」。"
	},
	{
		"name": "④ Leaky ReLU · 拯救死神经元",
		"short": "LeakyReLU",
		"col": Palette.GOLD,
		"era": "GAN 判别器 / 视觉改进网络",
		"pros": "负半轴保留微小斜率 α，避免神经元彻底死亡，全实数域都有梯度。",
		"cons": "负斜率 α 为人工超参数，且在原点仍存在一阶导数不连续折点。"
	},
	{
		"name": "⑤ GELU · 高斯误差平滑门控",
		"short": "GELU",
		"col": Palette.EMERALD,
		"era": "BERT / GPT-2 / ViT / MedSAM",
		"pros": "按标准正态分布 Φ(x) 平滑加权，全程可微无折点，负区有轻微非单调凹谷。",
		"cons": "计算比 ReLU 略重，但现代 GPU 张量核可融合加速。"
	},
	{
		"name": "⑥ SiLU / Swish · 大模型 SwiGLU 核心",
		"short": "SiLU",
		"col": Color("#38E8C6"),
		"era": "Llama / Qwen / DeepSeek (SwiGLU)",
		"pros": "自门控 x·σ(x) 平滑无界、梯度流动极佳；与门控线性单元结合组成现代 LLM 标配 SwiGLU。",
		"cons": "需多一次 Sigmoid 门控计算，但显著提升大模型收敛精度。"
	},
]

var _act_idx: int = ActKind.RELU
var _probe_x: float = 1.2
var _leaky_alpha: float = 0.10
var _show_all_overlay: bool = false
var _dragging: bool = false

var _top_plot_rect: Rect2 = Rect2()
var _bot_plot_rect: Rect2 = Rect2()

var _auto_demo := false
var _auto_dir := 1.0
var _auto_cycles := 0

var _canvas: Control
var _act_opt: OptionButton
var _x_slider: HSlider
var _x_lbl: Label
var _alpha_box: Control
var _alpha_slider: HSlider
var _alpha_lbl: Label
var _overlay_chk: CheckButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_03a"


func get_lab_title() -> String:
	return "1.3 激活函数全景 · 曲线形态、导数饱和与深层梯度存活"


func _ready() -> void:
	_build_ui()
	_update_formula()
	_update_status()


func _sigmoid(x: float) -> float:
	return 1.0 / (1.0 + exp(-clampf(x, -20.0, 20.0)))


func _eval_f(kind: int, x: float) -> float:
	match kind:
		ActKind.SIGMOID:
			return _sigmoid(x)
		ActKind.TANH:
			return tanh(x)
		ActKind.RELU:
			return maxf(0.0, x)
		ActKind.LEAKY_RELU:
			return x if x >= 0.0 else _leaky_alpha * x
		ActKind.GELU:
			# Accurate tanh approximation of x * Phi(x)
			var c := 0.7978845608 # sqrt(2 / pi)
			return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)))
		ActKind.SILU:
			return x * _sigmoid(x)
	return x


func _eval_df(kind: int, x: float) -> float:
	match kind:
		ActKind.SIGMOID:
			var s := _sigmoid(x)
			return s * (1.0 - s)
		ActKind.TANH:
			var th := tanh(x)
			return 1.0 - th * th
		ActKind.RELU:
			return 1.0 if x > 0.0 else 0.0
		ActKind.LEAKY_RELU:
			return 1.0 if x >= 0.0 else _leaky_alpha
		ActKind.GELU:
			var h := 1e-4
			return (_eval_f(ActKind.GELU, x + h) - _eval_f(ActKind.GELU, x - h)) / (2.0 * h)
		ActKind.SILU:
			var s := _sigmoid(x)
			return s + x * s * (1.0 - s)
	return 1.0


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 12)
	add_child(hbox)

	var canvas_panel := PanelContainer.new()
	canvas_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	canvas_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	canvas_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(canvas_panel)

	_canvas = Control.new()
	_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	canvas_panel.add_child(_canvas)

	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(288, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	side_panel.add_child(scroll)

	var col := VBoxContainer.new()
	col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	col.add_theme_constant_override("separation", 10)
	scroll.add_child(col)

	col.add_child(Palette.make_section_header(
		"激活函数家族",
		Palette.CYAN,
		"三代激活函数的演进主线",
		"从早期 Sigmoid/Tanh 的饱和困境，到 ReLU 开启深度学习，再到现代大模型标配 GELU / SiLU。",
		"[b][color=#38BDF8]一、第一代：饱和挤压（Sigmoid / Tanh）[/color][/b]\n" +
		"把任意实数压进有限区间，但两端极其平坦，导致反向传播梯度连乘指数归零。\n\n" +
		"[b][color=#FBBF24]二、第二代：分段线性（ReLU / Leaky ReLU）[/color][/b]\n" +
		"正半轴导数恒为 1，让百层网络第一次真正训得动；Leaky ReLU 进一步修复负半轴「死神经元」。\n\n" +
		"[b][color=#34D399]三、第三代：平滑自门控（GELU / SiLU·SwiGLU）[/color][/b]\n" +
		"ViT、BERT、Llama、Qwen、DeepSeek 的现代标配，在原点附近平滑过渡，兼顾梯度健康与高表达力。"
	))

	_act_opt = Palette.make_option_button()
	for i in range(ACTS_META.size()):
		_act_opt.add_item(str(ACTS_META[i]["name"]), i)
	_act_opt.selected = _act_idx
	_act_opt.item_selected.connect(func(idx: int) -> void:
		_act_idx = idx
		_alpha_box.visible = (_act_idx == ActKind.LEAKY_RELU)
		_update_formula()
		_update_status()
		pulse_symbol("fx", 0.55)
		_canvas.queue_redraw()
	)
	col.add_child(_act_opt)

	# Probe x slider
	var xh: Dictionary = Palette.make_param_header(
		"探针输入 x",
		Palette.GOLD,
		"实时切线斜率与导数",
		"拖动 x（或直接在画布上左右拖拽）观察曲线切线斜率如何实时映射为下方导数高度 f'(x)。",
		"重点体验：① 选 Sigmoid 把 x 拉到 3.5，看导数跌破 0.03；② 选 ReLU 把 x 从 +1 拖过 0 到 -1，看右侧 10 层梯度瞬间全灭！"
	)
	col.add_child(xh["row"])
	_x_lbl = xh["value_label"]
	_x_lbl.text = "+1.20"

	_x_slider = HSlider.new()
	_x_slider.min_value = -4.5
	_x_slider.max_value = 4.5
	_x_slider.step = 0.05
	_x_slider.value = _probe_x
	_x_slider.value_changed.connect(func(v: float) -> void:
		_probe_x = v
		_x_lbl.text = "%+.2f" % v
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_x_slider)

	# Leaky ReLU alpha slider
	_alpha_box = VBoxContainer.new()
	_alpha_box.add_theme_constant_override("separation", 4)
	_alpha_box.visible = false
	col.add_child(_alpha_box)

	var ah: Dictionary = Palette.make_param_header(
		"负半轴斜率 α",
		Palette.GOLD,
		"Leaky ReLU 负斜率",
		"当 x < 0 时输出 αx，保留微弱梯度防止神经元永久失活。",
		"典型取值为 0.01~0.20；当 α=0 时退化回普通 ReLU。"
	)
	_alpha_box.add_child(ah["row"])
	_alpha_lbl = ah["value_label"]
	_alpha_lbl.text = "0.10"

	_alpha_slider = HSlider.new()
	_alpha_slider.min_value = 0.01
	_alpha_slider.max_value = 0.30
	_alpha_slider.step = 0.01
	_alpha_slider.value = _leaky_alpha
	_alpha_slider.value_changed.connect(func(v: float) -> void:
		_leaky_alpha = v
		_alpha_lbl.text = "%.2f" % v
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_alpha_box.add_child(_alpha_slider)

	var ov_pair: Dictionary = Palette.make_toggle_with_help(
		"叠加对比全部曲线",
		_show_all_overlay,
		"同屏叠加对比",
		"把 6 种激活函数同时画在同一坐标系里，一眼看清 ReLU、GELU 与 SiLU 的细微平滑差异。",
		"开启后背景淡显其余 5 条函数曲线，方便课堂直观对照各代函数形态。"
	)
	_overlay_chk = ov_pair["check"]
	_overlay_chk.toggled.connect(func(v: bool) -> void:
		_show_all_overlay = v
		_canvas.queue_redraw()
	)
	col.add_child(ov_pair["row"])

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "下一种函数"
	step_btn.focus_mode = Control.FOCUS_NONE
	step_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	step_btn.pressed.connect(step_forward)
	btn_row.add_child(step_btn)

	var rst_btn := Button.new()
	rst_btn.text = "重置"
	rst_btn.focus_mode = Control.FOCUS_NONE
	rst_btn.pressed.connect(reset_lab)
	btn_row.add_child(rst_btn)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_btn.text = "⏸ 暂停演示" if v else "▶ 自动演示"
	)
	col.add_child(_auto_btn)

	var sp_panel := PanelContainer.new()
	sp_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Color(0.06, 0.09, 0.16, 0.92), Palette.PANEL_BORDER, 8, 1))
	col.add_child(sp_panel)

	_status_lbl = Label.new()
	_status_lbl.add_theme_font_size_override("font_size", 12)
	_status_lbl.add_theme_color_override("font_color", Palette.TEXT_MAIN)
	_status_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	sp_panel.add_child(_status_lbl)


func _process(delta: float) -> void:
	if _auto_demo:
		_probe_x += _auto_dir * delta * 2.1
		if _probe_x >= 4.2:
			_probe_x = 4.2
			_auto_dir = -1.0
		elif _probe_x <= -4.2:
			_probe_x = -4.2
			_auto_dir = 1.0
			_auto_cycles += 1
			_act_idx = (_act_idx + 1) % ACTS_META.size()
			_act_opt.selected = _act_idx
			_alpha_box.visible = (_act_idx == ActKind.LEAKY_RELU)
			pulse_symbol("fx", 0.5)
		_x_slider.set_value_no_signal(_probe_x)
		_x_lbl.text = "%+.2f" % _probe_x
		_update_formula()
		_update_status()
		_canvas.queue_redraw()


func step_forward() -> void:
	_act_idx = (_act_idx + 1) % ACTS_META.size()
	_act_opt.selected = _act_idx
	_alpha_box.visible = (_act_idx == ActKind.LEAKY_RELU)
	pulse_symbol("fx", 0.55)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_act_idx = ActKind.RELU
	_act_opt.selected = _act_idx
	_alpha_box.visible = false
	_probe_x = 1.2
	_x_slider.set_value_no_signal(1.2)
	_x_lbl.text = "+1.20"
	_leaky_alpha = 0.10
	_alpha_slider.set_value_no_signal(0.10)
	_alpha_lbl.text = "0.10"
	_show_all_overlay = false
	_overlay_chk.set_pressed_no_signal(false)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	var m: Dictionary = ACTS_META[_act_idx]
	var fx := _eval_f(_act_idx, _probe_x)
	var dfx := _eval_df(_act_idx, _probe_x)
	var surv10 := pow(absf(dfx), 10.0)
	var health := "✓ 梯度畅通健康"
	if absf(dfx) < 0.001:
		health = "✕ 死神经元区：导数归零，权重停止更新！"
	elif absf(dfx) < 0.12:
		health = "⚠ 严重饱和区：反向梯度几乎消失！"
	elif surv10 < 0.01:
		health = "⚠ 10 层连乘衰减至 %.5f（深层梯度消失）" % surv10
	_status_lbl.text = "代表应用：%s\n当前输出 f(%.2f) = %.3f  |  导数 f' = %.3f\n10 层连乘留存 |f'|^10 = %.4f\n%s" % [
		m["era"], _probe_x, fx, dfx, surv10, health
	]


func _update_formula() -> void:
	var fx := _eval_f(_act_idx, _probe_x)
	var dfx := _eval_df(_act_idx, _probe_x)
	var m: Dictionary = ACTS_META[_act_idx]
	var tokens: Array = []
	match _act_idx:
		ActKind.SIGMOID:
			tokens = [
				{"key": "fx", "text": "σ(x) = 1 / (1 + e^{-x}),    ", "color": Palette.HEX_CORAL},
				{"key": "df", "text": "σ'(x) = σ(x)·(1 - σ(x)) ≤ 0.25", "color": Palette.HEX_GOLD},
			]
		ActKind.TANH:
			tokens = [
				{"key": "fx", "text": "tanh(x) = (e^x - e^{-x}) / (e^x + e^{-x}),    ", "color": Palette.HEX_VIOLET},
				{"key": "df", "text": "tanh'(x) = 1 - tanh^2(x)", "color": Palette.HEX_GOLD},
			]
		ActKind.RELU:
			tokens = [
				{"key": "fx", "text": "ReLU(x) = max(0, x),    ", "color": Palette.HEX_CYAN},
				{"key": "df", "text": "ReLU'(x) = 1 (x>0)  |  0 (x<0)", "color": Palette.HEX_GOLD},
			]
		ActKind.LEAKY_RELU:
			tokens = [
				{"key": "fx", "text": "LeakyReLU(x) = max(α·x, x),    ", "color": Palette.HEX_GOLD},
				{"key": "df", "text": "f'(x) = 1 (x≥0)  |  α (x<0)", "color": Palette.HEX_EMERALD},
			]
		ActKind.GELU:
			tokens = [
				{"key": "fx", "text": "GELU(x) = x · Φ(x),    ", "color": Palette.HEX_EMERALD},
				{"key": "df", "text": "Φ(x) = 0.5·(1 + erf(x / √2))", "color": Palette.HEX_GOLD},
			]
		ActKind.SILU:
			tokens = [
				{"key": "fx", "text": "SiLU(x) = x · σ(x),    ", "color": Palette.HEX_CYAN},
				{"key": "df", "text": "SwiGLU(x) = SiLU(xW) ⊙ (xV)", "color": Palette.HEX_GOLD},
			]

	var sub := "x = %+.2f  |  f(x) = %+.3f  |  f'(x) = %+.3f  |  |f'(x)|^10 = %.5f" % [
		_probe_x, fx, dfx, pow(absf(dfx), 10.0)
	]
	var detail := "[b][color=#38BDF8]一、%s 特点剖析[/color][/b]\n" % str(m["short"]) + \
		"• [color=#34D399][b]优势[/b][/color]：%s\n" % str(m["pros"]) + \
		"• [color=#FB7185][b]局限[/b][/color]：%s\n\n" % str(m["cons"]) + \
		"[b][color=#FBBF24]二、为什么必须盯紧导数 f'(x)？[/color][/b]\n" + \
		"在 1.5 反向传播链式法则中，梯度每往回穿过一层都要乘以该层的激活导数 f'(x)。只要 |f'(x)| 长期小于 1（如 Sigmoid 最大仅 0.25），连乘 10 层后梯度就会指数蒸发！"
	emit_formula("激活函数 · " + str(m["short"]), tokens, sub, "", str(m["pros"]), detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed and (_top_plot_rect.has_point(mb.position) or _bot_plot_rect.has_point(mb.position)):
				_dragging = true
				_update_probe_from_x(mb.position.x)
			else:
				_dragging = false
	elif event is InputEventMouseMotion and _dragging:
		var mm := event as InputEventMouseMotion
		_update_probe_from_x(mm.position.x)


func _update_probe_from_x(screen_x: float) -> void:
	if _top_plot_rect.size.x <= 1.0:
		return
	var frac := clampf((screen_x - _top_plot_rect.position.x) / _top_plot_rect.size.x, 0.0, 1.0)
	_probe_x = clampf(lerpf(-4.5, 4.5, frac), -4.5, 4.5)
	_x_slider.set_value_no_signal(_probe_x)
	_x_lbl.text = "%+.2f" % _probe_x
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return

	var pad := 16.0
	var split_x := sz.x * 0.65
	var plot_w := split_x - pad * 2.0 - 26.0
	var plot_x := pad + 26.0

	var top_h := (sz.y - 86.0) * 0.56
	var bot_h := (sz.y - 86.0) * 0.44
	_top_plot_rect = Rect2(plot_x, 38.0, plot_w, top_h)
	_bot_plot_rect = Rect2(plot_x, 38.0 + top_h + 32.0, plot_w, bot_h)

	var m: Dictionary = ACTS_META[_act_idx]
	var accent: Color = m["col"]

	# --- Top Plot: Activation Curve f(x) + Live Tangent Line ---
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 激活函数曲线 f(x) 与切线斜率（在图上左右拖拽探针 x）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, accent)
	_canvas.draw_rect(_top_plot_rect, Color(0.055, 0.080, 0.140, 0.94), true)
	_canvas.draw_rect(_top_plot_rect, Palette.PANEL_BORDER, false, 1.4)

	var x_min := -4.5
	var x_max := 4.5
	var y_min := -1.6
	var y_max := 4.2

	var map_top := func(x: float, y: float) -> Vector2:
		var fx := (x - x_min) / (x_max - x_min)
		var fy := clampf((y - y_min) / (y_max - y_min), 0.0, 1.0)
		return Vector2(_top_plot_rect.position.x + fx * _top_plot_rect.size.x, _top_plot_rect.position.y + (1.0 - fy) * _top_plot_rect.size.y)

	# Shade saturation / dying zones subtly
	if _act_idx == ActKind.SIGMOID or _act_idx == ActKind.TANH:
		var sat_thr := 3.0 if _act_idx == ActKind.SIGMOID else 2.4
		var p_l: Vector2 = map_top.call(-sat_thr, 0.0)
		var p_r: Vector2 = map_top.call(sat_thr, 0.0)
		_canvas.draw_rect(Rect2(_top_plot_rect.position.x, _top_plot_rect.position.y, p_l.x - _top_plot_rect.position.x, top_h), Color(0.95, 0.30, 0.42, 0.11), true)
		_canvas.draw_rect(Rect2(p_r.x, _top_plot_rect.position.y, _top_plot_rect.end.x - p_r.x, top_h), Color(0.95, 0.30, 0.42, 0.11), true)
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(_top_plot_rect.position.x + 6, _top_plot_rect.position.y + 18), "饱和区", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL)
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(p_r.x + 6, _top_plot_rect.position.y + 18), "饱和区", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL)
	elif _act_idx == ActKind.RELU:
		var p0: Vector2 = map_top.call(0.0, 0.0)
		_canvas.draw_rect(Rect2(_top_plot_rect.position.x, _top_plot_rect.position.y, p0.x - _top_plot_rect.position.x, top_h), Color(0.95, 0.30, 0.42, 0.10), true)
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(_top_plot_rect.position.x + 8, _top_plot_rect.position.y + 18), "死神经元区 (f'=0)", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL)

	# Axes for top plot
	var zero_top: Vector2 = map_top.call(0.0, 0.0)
	_canvas.draw_line(Vector2(_top_plot_rect.position.x, zero_top.y), Vector2(_top_plot_rect.end.x, zero_top.y), Palette.AXIS_COLOR, 1.2)
	_canvas.draw_line(Vector2(zero_top.x, _top_plot_rect.position.y), Vector2(zero_top.x, _top_plot_rect.end.y), Palette.AXIS_COLOR, 1.2)
	for tick: int in [-1, 0, 1, 2, 3, 4]:
		var py: float = (map_top.call(0.0, float(tick)) as Vector2).y
		_canvas.draw_line(Vector2(_top_plot_rect.position.x, py), Vector2(_top_plot_rect.end.x, py), Palette.GRID_DIM, 1.0)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(pad - 2, py + 4), "%+d" % tick, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)

	# Optional overlay of all 6 curves
	if _show_all_overlay:
		for k in range(ACTS_META.size()):
			if k == _act_idx:
				continue
			var oc: Color = ACTS_META[k]["col"]
			var opts := PackedVector2Array()
			for s in range(91):
				var xv := lerpf(x_min, x_max, float(s) / 90.0)
				opts.append(map_top.call(xv, _eval_f(k, xv)))
			_canvas.draw_polyline(opts, Color(oc.r, oc.g, oc.b, 0.32), 1.4, true)

	# Active curve f(x)
	var f_pts := PackedVector2Array()
	for s in range(121):
		var xv := lerpf(x_min, x_max, float(s) / 120.0)
		f_pts.append(map_top.call(xv, _eval_f(_act_idx, xv)))
	Palette.draw_glow_polyline(_canvas, f_pts, accent, 2.8, 0.28)

	# Live tangent line at probe_x
	var fy_val := _eval_f(_act_idx, _probe_x)
	var df_val := _eval_df(_act_idx, _probe_x)
	var p_dot: Vector2 = map_top.call(_probe_x, fy_val)
	var t_a: Vector2 = map_top.call(_probe_x - 1.1, fy_val - df_val * 1.1)
	var t_b: Vector2 = map_top.call(_probe_x + 1.1, fy_val + df_val * 1.1)
	Palette.draw_glow_line(_canvas, t_a, t_b, Palette.GOLD, 2.0, 0.22)
	Palette.draw_glow_dot(_canvas, p_dot, 6.5, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, p_dot + Vector2(10, -8), "f=%.2f" % fy_val, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)

	# --- Bottom Plot: Derivative f'(x) ---
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, _bot_plot_rect.position.y - 10.0), "② 导数曲线 f'(x)（决定反向传播梯度能否顺利通过）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)
	_canvas.draw_rect(_bot_plot_rect, Color(0.055, 0.080, 0.140, 0.94), true)
	_canvas.draw_rect(_bot_plot_rect, Palette.PANEL_BORDER, false, 1.4)

	var dy_min := -0.25
	var dy_max := 1.25
	var map_bot := func(x: float, y: float) -> Vector2:
		var fx := (x - x_min) / (x_max - x_min)
		var fy := clampf((y - dy_min) / (dy_max - dy_min), 0.0, 1.0)
		return Vector2(_bot_plot_rect.position.x + fx * _bot_plot_rect.size.x, _bot_plot_rect.position.y + (1.0 - fy) * _bot_plot_rect.size.y)

	var zero_bot: Vector2 = map_bot.call(0.0, 0.0)
	var one_bot: Vector2 = map_bot.call(0.0, 1.0)
	_canvas.draw_line(Vector2(_bot_plot_rect.position.x, zero_bot.y), Vector2(_bot_plot_rect.end.x, zero_bot.y), Palette.AXIS_COLOR, 1.2)
	_canvas.draw_line(Vector2(_bot_plot_rect.position.x, one_bot.y), Vector2(_bot_plot_rect.end.x, one_bot.y), Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.35), 1.1, true)
	_canvas.draw_line(Vector2(zero_bot.x, _bot_plot_rect.position.y), Vector2(zero_bot.x, _bot_plot_rect.end.y), Palette.AXIS_COLOR, 1.2)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(pad - 2, one_bot.y + 4), "1.0", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(pad - 2, zero_bot.y + 4), "0.0", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_DIM)

	# Derivative polyline (split at x=0 for ReLU/LeakyReLU step jump so it looks crisp)
	var df_pts := PackedVector2Array()
	for s in range(121):
		var xv := lerpf(x_min, x_max, float(s) / 120.0)
		df_pts.append(map_bot.call(xv, _eval_df(_act_idx, xv)))
	Palette.draw_glow_polyline(_canvas, df_pts, Palette.GOLD, 2.4, 0.25)

	# Linked vertical crosshair from top probe straight down to bottom derivative dot
	var p_df: Vector2 = map_bot.call(_probe_x, df_val)
	_canvas.draw_line(Vector2(p_dot.x, _top_plot_rect.position.y), Vector2(p_dot.x, _bot_plot_rect.end.y), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.35), 1.3, true)
	Palette.draw_glow_dot(_canvas, p_df, 6.0, Palette.EMERALD if absf(df_val) > 0.5 else Palette.CORAL)
	Palette.draw_text(_canvas, Palette.font_math, p_df + Vector2(10, -6), "f'=%.3f" % df_val, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# X-axis tick labels under bottom plot
	for tx: int in [-4, -2, 0, 2, 4]:
		var px: float = (map_bot.call(float(tx), 0.0) as Vector2).x
		Palette.draw_text(_canvas, Palette.font_math, Vector2(px - 8, _bot_plot_rect.end.y + 14), "%+d" % tx, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	# --- Divider ---
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# --- Right Panel: 10-Layer Backprop Gradient Survival Meter ---
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "③ 10 层连乘梯度存活仪 |f'(x)|^L", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD if absf(df_val) > 0.5 else Palette.CORAL)

	var sr := Rect2(rx, 38.0, rw, sz.y - 54.0)
	_canvas.draw_rect(sr, Color(0.055, 0.080, 0.140, 0.94), true)
	_canvas.draw_rect(sr, Palette.PANEL_BORDER, false, 1.4)

	var bar_x := sr.position.x + 54.0
	var bar_max_w := sr.size.x - 118.0
	var row_h := (sr.size.y - 74.0) / 10.0

	for layer_i in range(1, 11):
		var surv := clampf(pow(absf(df_val), float(layer_i)), 0.0, 1.2)
		var frac := clampf(surv, 0.0, 1.0)
		var ry := sr.position.y + 16.0 + float(layer_i - 1) * row_h
		var bcol := Palette.EMERALD if surv > 0.35 else (Palette.GOLD if surv > 0.05 else Palette.CORAL)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(sr.position.x + 10, ry + row_h * 0.65), "L = %2d" % layer_i, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
		var bh := maxf(10.0, row_h - 8.0)
		var by := ry + (row_h - bh) * 0.5
		_canvas.draw_rect(Rect2(bar_x, by, bar_max_w, bh), Color(0.10, 0.13, 0.21, 0.85), true)
		if frac > 0.002:
			_canvas.draw_rect(Rect2(bar_x, by, maxf(3.0, bar_max_w * frac), bh), bcol, true)
		var val_s := "%.3f" % surv if surv >= 0.001 else ("0.000" if surv <= 1e-8 else "<.001")
		Palette.draw_text(_canvas, Palette.font_math, Vector2(bar_x + bar_max_w + 6, by + bh * 0.82), val_s, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, bcol)

	var foot_y := sr.end.y - 42.0
	var summary := "正区梯度恒通无损！" if (_act_idx == ActKind.RELU and _probe_x > 0.0) else ("Sigmoid 最高仅 0.25，10 层必消失！" if _act_idx == ActKind.SIGMOID else ("平滑过渡，现代大模型首选！" if _act_idx >= ActKind.GELU else "拖动 x 观察饱和/死区变化！"))
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(sr.position.x + 10, foot_y + 12), summary, HORIZONTAL_ALIGNMENT_LEFT, int(rw - 20.0), 11, accent)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(sr.position.x + 10, foot_y + 32), "连乘 |f'(x)|^10 = %.5f" % pow(absf(df_val), 10.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
