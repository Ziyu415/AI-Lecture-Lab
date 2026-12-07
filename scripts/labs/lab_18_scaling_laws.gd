extends LabBase
## Lab 4.2: Scaling Laws (Chinchilla Compute-Optimal N vs D) & Test-Time Compute Scaling
## Mode 0: Hoffmann/Chinchilla power-law iso-FLOPs contour & optimal D ≈ 20N trade-off
## Mode 1: Test-Time Scaling (System 1 vs CoT Thinking vs Best-of-K Verification on clinical diagnosis)

enum Mode { CHINCHILLA, TEST_TIME }

const FLOP_BUDGETS: Array = [
	{"exp": 21.0, "label": "10²¹ FLOPs（小规模医学预训练）"},
	{"exp": 22.0, "label": "10²² FLOPs（7B 级别预训练）"},
	{"exp": 23.0, "label": "10²³ FLOPs（Chinchilla 70B 级）"},
	{"exp": 24.0, "label": "10²⁴ FLOPs（前沿基础模型级）"},
]

const REASONING_STEPS: Array = [
	"① 识别主诉：62岁男性，活动后胸闷 3 周",
	"② 关联检验：BNP 显著升高，肌钙蛋白轻度升高",
	"③ 影像交叉核验：胸片示心影增大 + 肺纹理增粗",
	"④ 排除干扰项：D-二聚体阴性，降低肺栓塞可能",
	"⑤ 综合鉴诊：心衰失代偿，建议心脏超声与利尿评估",
	"⑥ 自我复核：核对肾功能与电解质后给出安全剂量",
]

var _mode: int = Mode.CHINCHILLA
var _budget_idx: int = 2
var _split_bias: float = 0.0   # -1.2 (too small N, huge D) .. 0.0 (optimal) .. +1.2 (over-param N, too little D)
var _think_budget: float = 16.0 # 1 .. 64 relative test-time compute

var _pulse: float = 0.0
var _auto_demo := false
var _auto_timer := 0.0
var _auto_dir := 1.0

var _canvas: Control
var _mode_opt: OptionButton
var _budget_opt: OptionButton
var _budget_box: Control
var _split_slider: HSlider
var _split_val_lbl: Label
var _think_box: Control
var _think_slider: HSlider
var _think_val_lbl: Label
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_18"


func get_lab_title() -> String:
	return "4.2 Scaling Laws 与推理扩展 · Chinchilla 配比与慢思考"


func _ready() -> void:
	_build_ui()
	_update_formula()
	_update_status()


# Chinchilla power law: L(N, D) = 1.69 + 406.4 / N^0.34 + 410.7 / D^0.28
func _chinchilla_loss(n_params: float, d_tokens: float) -> float:
	return 1.69 + 406.4 / pow(maxf(n_params, 1e6), 0.34) + 410.7 / pow(maxf(d_tokens, 1e6), 0.28)


# Compute optimal N* and D* for C = 6*N*D (approx N* ~ (C/120)^0.5, D* ~ 20*N*)
func _optimal_nd(c_flops: float) -> Vector2:
	var n_opt := sqrt(c_flops / 120.0)
	var d_opt := c_flops / (6.0 * n_opt)
	return Vector2(n_opt, d_opt)


func _current_nd() -> Vector2:
	var c_flops := pow(10.0, float(FLOP_BUDGETS[_budget_idx]["exp"]))
	var opt := _optimal_nd(c_flops)
	var factor := pow(10.0, _split_bias)
	var n := opt.x * factor
	var d := c_flops / (6.0 * n)
	return Vector2(n, d)


func _fmt_sci(v: float) -> String:
	if v >= 1e12:
		return "%.2fT" % (v / 1e12)
	if v >= 1e9:
		return "%.2fB" % (v / 1e9)
	if v >= 1e6:
		return "%.1fM" % (v / 1e6)
	return "%.0f" % v


func _test_time_acc(budget: float, kind: int) -> float:
	# kind 0: System 1 fast (flat), kind 1: CoT thinking, kind 2: CoT + Verifier Best-of-K
	var lb := log(maxf(budget, 1.0)) / log(2.0) # 0 .. 6
	if kind == 0:
		return 0.54
	if kind == 1:
		return clampf(0.54 + 0.055 * lb, 0.54, 0.90)
	return clampf(0.54 + 0.066 * lb, 0.54, 0.95)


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
		"扩展律阶段",
		Palette.CYAN,
		"预训练 Scaling vs 推理时 Scaling",
		"两大缩放定律共同驱动现代大模型：训练阶段拼 N 与 D 配比，推理阶段拼慢思考步数。",
		"[b][color=#38BDF8]一、预训练 Scaling Laws（Chinchilla）[/color][/b]\n" +
		"模型损失随参数量 N、数据量 D 呈幂律下降。在固定算力 C ≈ 6ND 下，参数和数据必须按 [color=#34D399]D ≈ 20N[/color] 同步放大；盲目堆大模型却喂不够数据（欠训练）会严重浪费算力。\n\n" +
		"[b][color=#FBBF24]二、Test-Time Scaling（o1 / DeepSeek-R1）[/color][/b]\n" +
		"面对疑难医学鉴别诊断，不改模型权重，在推理时让模型展开思维链 CoT 与自我验证，准确率同样随推理算力呈对数线性攀升！"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① 预训练 Chinchilla 配比", Mode.CHINCHILLA)
	_mode_opt.add_item("② 推理时 Test-Time Scaling", Mode.TEST_TIME)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_budget_box.visible = (_mode == Mode.CHINCHILLA)
		_think_box.visible = (_mode == Mode.TEST_TIME)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# Chinchilla controls
	_budget_box = VBoxContainer.new()
	_budget_box.add_theme_constant_override("separation", 8)
	col.add_child(_budget_box)

	_budget_box.add_child(Palette.make_section_header(
		"总算力预算 C",
		Palette.GOLD,
		"等算力约束 C = 6ND",
		"Transformer 前向+反向每参数每 Token 约消耗 6 次浮点运算。",
		"[b][color=#FBBF24]C ≈ 6 N D[/color][/b]\n固定总算力预算 C 时，模型参数 N 扩大 10 倍，能喂进去的训练 Token 数 D 就必须缩水 10 倍。"
	))

	_budget_opt = Palette.make_option_button()
	for i in range(FLOP_BUDGETS.size()):
		_budget_opt.add_item(str(FLOP_BUDGETS[i]["label"]), i)
	_budget_opt.selected = _budget_idx
	_budget_opt.item_selected.connect(func(idx: int) -> void:
		_budget_idx = idx
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_budget_box.add_child(_budget_opt)

	var sh: Dictionary = Palette.make_param_header(
		"N / D 分配偏移",
		Palette.EMERALD,
		"过参数化 vs 欠训练",
		"向左偏重多数据小模型，向右偏重大模型少数据，居中为 Chinchilla 最优点。",
		"[b][color=#34D399]寻找 U 型谷底[/color][/b]\n• 偏移 < 0：小模型喂极多数据（适合极低推理延迟的端侧部署，如 Llama-3 8B 喂 15T Token）。\n• 偏移 = 0：预训练单次算力最优（D ≈ 20N）。\n• 偏移 > 0：大模型欠训练，算力利用率最差。"
	)
	_budget_box.add_child(sh["row"])
	_split_val_lbl = sh["value_label"]
	_split_val_lbl.text = "最优 0.0"

	_split_slider = HSlider.new()
	_split_slider.min_value = -1.1
	_split_slider.max_value = 1.1
	_split_slider.step = 0.05
	_split_slider.value = _split_bias
	_split_slider.value_changed.connect(func(v: float) -> void:
		_split_bias = v
		_split_val_lbl.text = "%+.2f" % v
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_budget_box.add_child(_split_slider)

	# Test-time controls
	_think_box = VBoxContainer.new()
	_think_box.add_theme_constant_override("separation", 6)
	_think_box.visible = false
	col.add_child(_think_box)

	var th: Dictionary = Palette.make_param_header(
		"推理思考算力倍率",
		Palette.GOLD,
		"慢思考预算",
		"调大推理算力倍率，观察思维链步数逐步展开以及临床鉴别诊断准确率攀升。",
		"[b][color=#FBBF24]用推理时间换临床正确率[/color][/b]\n常规回答只生成几十个词（1×）；慢思考推理模型会展开 6 步以上的证据核对、排除法与自我复核，显著减少漏诊。"
	)
	_think_box.add_child(th["row"])
	_think_val_lbl = th["value_label"]
	_think_val_lbl.text = "16×"

	_think_slider = HSlider.new()
	_think_slider.min_value = 1.0
	_think_slider.max_value = 64.0
	_think_slider.step = 1.0
	_think_slider.value = _think_budget
	_think_slider.value_changed.connect(func(v: float) -> void:
		_think_budget = v
		_think_val_lbl.text = "%d×" % int(v)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_think_box.add_child(_think_slider)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "一键最优点"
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
		_auto_timer = 0.0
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
	_pulse += delta * 2.4
	if _auto_demo:
		if _mode == Mode.CHINCHILLA:
			_split_bias += _auto_dir * delta * 0.45
			if _split_bias >= 1.0:
				_split_bias = 1.0
				_auto_dir = -1.0
			elif _split_bias <= -1.0:
				_split_bias = -1.0
				_auto_dir = 1.0
			_split_slider.set_value_no_signal(_split_bias)
			_split_val_lbl.text = "%+.2f" % _split_bias
			_update_formula()
			_update_status()
		else:
			_think_budget += delta * 14.0
			if _think_budget > 64.0:
				_think_budget = 1.0
			_think_slider.set_value_no_signal(_think_budget)
			_think_val_lbl.text = "%d×" % int(_think_budget)
			_update_formula()
			_update_status()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.CHINCHILLA:
		_split_bias = 0.0
		_split_slider.set_value_no_signal(0.0)
		_split_val_lbl.text = "最优 0.0"
		pulse_symbol("nd", 0.6)
	else:
		_think_budget = minf(_think_budget * 2.0, 64.0) if _think_budget < 64.0 else 1.0
		_think_slider.set_value_no_signal(_think_budget)
		_think_val_lbl.text = "%d×" % int(_think_budget)
		pulse_symbol("tt", 0.6)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_budget_idx = 2
	_budget_opt.selected = 2
	_split_bias = 0.0
	_split_slider.set_value_no_signal(0.0)
	_split_val_lbl.text = "最优 0.0"
	_think_budget = 16.0
	_think_slider.set_value_no_signal(16.0)
	_think_val_lbl.text = "16×"
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.CHINCHILLA:
		var nd := _current_nd()
		var loss := _chinchilla_loss(nd.x, nd.y)
		var c_flops := pow(10.0, float(FLOP_BUDGETS[_budget_idx]["exp"]))
		var opt := _optimal_nd(c_flops)
		var opt_loss := _chinchilla_loss(opt.x, opt.y)
		var state := "处于 Chinchilla 最优谷底"
		if _split_bias > 0.25:
			state = "模型偏大、数据不足（欠训练）"
		elif _split_bias < -0.25:
			state = "小模型多数据（推理更省但训练未达最低损）"
		_status_lbl.text = "当前参数 N = %s  |  数据 D = %s\n比例 D / N = %.1f（最优 ≈ 20）\n交叉熵损失 L = %.3f（最优 %.3f）\n%s" % [
			_fmt_sci(nd.x), _fmt_sci(nd.y), nd.y / maxf(nd.x, 1.0), loss, opt_loss, state
		]
	else:
		var a0 := _test_time_acc(_think_budget, 0) * 100.0
		var a1 := _test_time_acc(_think_budget, 1) * 100.0
		var a2 := _test_time_acc(_think_budget, 2) * 100.0
		var steps := clampi(int(round(log(maxf(_think_budget, 1.0)) / log(2.0))), 0, REASONING_STEPS.size())
		_status_lbl.text = "推理算力预算：%d×（展开 %d/%d 步思维链）\n直觉快答：%.1f%%\n慢思考 CoT：%.1f%%\nCoT + 复核投票：%.1f%%" % [
			int(_think_budget), steps, REASONING_STEPS.size(), a0, a1, a2
		]


func _update_formula() -> void:
	if _mode == Mode.CHINCHILLA:
		var nd := _current_nd()
		var loss := _chinchilla_loss(nd.x, nd.y)
		var tokens: Array = [
			{"key": "l", "text": "L(N, D) = E + A / ", "color": Palette.HEX_TEXT},
			{"key": "nd", "text": "N^α + B / D^β", "color": Palette.HEX_CYAN},
			{"key": "c", "text": ",    C ≈ 6·N·D  (D* ≈ 20·N*)", "color": Palette.HEX_GOLD},
		]
		var sub := "N = %s  |  D = %s  |  D/N = %.1f  |  Loss = %.3f" % [
			_fmt_sci(nd.x), _fmt_sci(nd.y), nd.y / maxf(nd.x, 1.0), loss
		]
		var detail := "[b][color=#38BDF8]Chinchilla 缩放律核心公式[/color][/b]\n" + \
			"• [b]E ≈ 1.69[/b]：自然语言的不可约熵下界（永远无法降到 0）。\n" + \
			"• [color=#38BDF8][b]A / N^α[/b][/color]：模型容量瓶颈项（参数不够多导致欠拟合）。\n" + \
			"• [color=#FBBF24][b]B / D^β[/b][/color]：数据规模瓶颈项（语料不够多导致欠训练）。\n" + \
			"在预算 C = 6ND 固定时，两项达成平衡即为最优配比 D* ≈ 20 N*。"
		emit_formula("Chinchilla Scaling Law", tokens, sub, "", "定量揭示参数规模 N、数据量 D 与预训练算力 C 之间的幂律最优解。", detail)
	else:
		var a2 := _test_time_acc(_think_budget, 2) * 100.0
		var tokens: Array = [
			{"key": "acc", "text": "Acc(B) ≈ Acc_0 + ", "color": Palette.HEX_TEXT},
			{"key": "tt", "text": "k · log_2(B_test)", "color": Palette.HEX_EMERALD},
			{"key": "ver", "text": ",   y* = argmax_y V(x, y)", "color": Palette.HEX_GOLD},
		]
		var sub := "B_test = %dx  |  Fast = 54.0%%  |  CoT = %.1f%%  |  CoT+Verify = %.1f%%" % [
			int(_think_budget), _test_time_acc(_think_budget, 1) * 100.0, a2
		]
		var detail := "[b][color=#34D399]推理时扩展定律（Test-Time Compute）[/color][/b]\n" + \
			"在固定模型参数下，把计算预算花在推理期（长思维链 CoT 逐步推理 + 多路径采样并用验证器 V(x,y) 挑选最佳答案），在医学复杂诊断与数学推理任务上可持续突破单次直觉回答的天花板。"
		emit_formula("Test-Time Compute Scaling", tokens, sub, "", "不改模型权重，通过延长推理思维链与验证预算换取更高临床诊断精度。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.CHINCHILLA:
		_draw_chinchilla(sz)
	else:
		_draw_test_time(sz)


func _draw_chinchilla(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.54

	# --- Left: Log-Log (N, D) Iso-FLOPs Map ---
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 等算力面（对数坐标 N vs D）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
	var plot_r := Rect2(pad + 36.0, 42.0, split_x - pad * 2.0 - 44.0, sz.y - 86.0)
	_canvas.draw_rect(plot_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(plot_r, Palette.PANEL_BORDER, false, 1.4)

	# N range: 10^8 .. 10^12 (log10: 8..12); D range: 10^9 .. 10^13 (log10: 9..13)
	var map_pt := func(log_n: float, log_d: float) -> Vector2:
		var fx := clampf((log_n - 8.0) / 4.0, 0.0, 1.0)
		var fy := clampf((log_d - 9.0) / 4.0, 0.0, 1.0)
		return Vector2(plot_r.position.x + fx * plot_r.size.x, plot_r.position.y + (1.0 - fy) * plot_r.size.y)

	# Subtle grid
	for k in range(5):
		var gx := plot_r.position.x + float(k) / 4.0 * plot_r.size.x
		var gy := plot_r.position.y + float(k) / 4.0 * plot_r.size.y
		_canvas.draw_line(Vector2(gx, plot_r.position.y), Vector2(gx, plot_r.position.y + plot_r.size.y), Palette.GRID_DIM, 1.0)
		_canvas.draw_line(Vector2(plot_r.position.x, gy), Vector2(plot_r.position.x + plot_r.size.x, gy), Palette.GRID_DIM, 1.0)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(gx - 12, plot_r.position.y + plot_r.size.y + 16), "10^%d" % (8 + k), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(plot_r.position.x - 34, plot_r.position.y + plot_r.size.y - float(k) / 4.0 * plot_r.size.y + 4), "10^%d" % (9 + k), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(plot_r.position.x + plot_r.size.x * 0.32, plot_r.position.y + plot_r.size.y + 32), "模型参数量 N", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(plot_r.position.x + 6, plot_r.position.y + 16), "训练 Token 数 D", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# Draw Chinchilla optimal line D = 20 * N (log_d = log_n + 1.301)
	var opt_p0: Vector2 = map_pt.call(8.0, 9.301)
	var opt_p1: Vector2 = map_pt.call(11.699, 13.0)
	Palette.draw_glow_line(_canvas, opt_p0, opt_p1, Palette.EMERALD, 2.2)
	Palette.draw_text(_canvas, Palette.font_bold, opt_p0.lerp(opt_p1, 0.72) + Vector2(-72, -10), "D* ≈ 20·N*", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# Draw iso-FLOPs lines for each budget
	for b_i in range(FLOP_BUDGETS.size()):
		var c_exp: float = float(FLOP_BUDGETS[b_i]["exp"])
		var sum_nd := c_exp - log(6.0) / log(10.0)
		var pts := PackedVector2Array()
		for s in range(25):
			var ln := 8.0 + 4.0 * float(s) / 24.0
			var ld := sum_nd - ln
			if ld >= 9.0 and ld <= 13.0:
				pts.append(map_pt.call(ln, ld))
		if pts.size() >= 2:
			var is_cur := (b_i == _budget_idx)
			var col := Palette.GOLD if is_cur else Color(0.45, 0.55, 0.75, 0.35)
			if is_cur:
				Palette.draw_glow_polyline(_canvas, pts, col, 2.4, 0.25)
			else:
				_canvas.draw_polyline(pts, col, 1.3, true)

	# Draw optimal point and current point on selected iso-FLOPs line
	var c_flops := pow(10.0, float(FLOP_BUDGETS[_budget_idx]["exp"]))
	var opt := _optimal_nd(c_flops)
	var cur := _current_nd()
	var sp_opt: Vector2 = map_pt.call(log(opt.x) / log(10.0), log(opt.y) / log(10.0))
	var sp_cur: Vector2 = map_pt.call(log(cur.x) / log(10.0), log(cur.y) / log(10.0))
	Palette.draw_glow_dot(_canvas, sp_opt, 6.0, Palette.EMERALD)
	Palette.draw_glow_dot(_canvas, sp_cur, 7.5, Palette.CORAL if absf(_split_bias) > 0.25 else Palette.GOLD)

	# --- Right: U-shaped Iso-FLOPs Loss Curve ---
	var rx := split_x + 12.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 固定算力下的 U 型损失谷底", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var cr := Rect2(rx, 42.0, rw, sz.y - 86.0)
	_canvas.draw_rect(cr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cr, Palette.PANEL_BORDER, false, 1.4)

	var min_l := _chinchilla_loss(opt.x, opt.y)
	var max_l := maxf(_chinchilla_loss(opt.x * pow(10.0, 1.15), c_flops / (6.0 * opt.x * pow(10.0, 1.15))), _chinchilla_loss(opt.x * pow(10.0, -1.15), c_flops / (6.0 * opt.x * pow(10.0, -1.15))))
	var l_lo := min_l - 0.12
	var l_hi := max_l + 0.12

	var curve := PackedVector2Array()
	for s in range(45):
		var bias := -1.1 + 2.2 * float(s) / 44.0
		var n := opt.x * pow(10.0, bias)
		var d := c_flops / (6.0 * n)
		var lv := _chinchilla_loss(n, d)
		var fx := float(s) / 44.0
		var fy := clampf((lv - l_lo) / maxf(l_hi - l_lo, 0.05), 0.0, 1.0)
		curve.append(Vector2(cr.position.x + 16.0 + fx * (cr.size.x - 32.0), cr.position.y + cr.size.y - 24.0 - fy * (cr.size.y - 52.0)))

	Palette.draw_glow_polyline(_canvas, curve, Palette.CYAN, 2.6, 0.28)

	# Vertical optimal marker
	var opt_x := cr.position.x + 16.0 + 0.5 * (cr.size.x - 32.0)
	_canvas.draw_line(Vector2(opt_x, cr.position.y + 14.0), Vector2(opt_x, cr.position.y + cr.size.y - 14.0), Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.55), 1.4, true)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(opt_x - 38.0, cr.position.y + 24.0), "Chinchilla 最优", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# Current ball on U-curve
	var cur_fx := (_split_bias + 1.1) / 2.2
	var cur_l := _chinchilla_loss(cur.x, cur.y)
	var cur_fy := clampf((cur_l - l_lo) / maxf(l_hi - l_lo, 0.05), 0.0, 1.0)
	var ball := Vector2(cr.position.x + 16.0 + cur_fx * (cr.size.x - 32.0), cr.position.y + cr.size.y - 24.0 - cur_fy * (cr.size.y - 52.0))
	Palette.draw_glow_dot(_canvas, ball, 7.5, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, ball + Vector2(-24, -14), "L=%.3f" % cur_l, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(cr.position.x + 12, cr.position.y + cr.size.y + 18), "← 偏小模型多数据", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(cr.position.x + cr.size.x - 116, cr.position.y + cr.size.y + 18), "偏大模型欠训练 →", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)


func _draw_test_time(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.52

	# --- Left: Clinical CoT Reasoning Steps Lighting Up ---
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 临床鉴别诊断慢思考链（随预算逐步展开）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var active_steps := clampi(int(round(log(maxf(_think_budget, 1.0)) / log(2.0))), 0, REASONING_STEPS.size())
	var box_w := split_x - pad * 2.0
	var row_h := (sz.y - 70.0) / float(REASONING_STEPS.size())
	for i in range(REASONING_STEPS.size()):
		var ry := 44.0 + float(i) * row_h
		var r := Rect2(pad, ry, box_w, row_h - 8.0)
		var lit := (i < active_steps)
		var fill := Color(0.08, 0.24, 0.30, 0.94) if lit else Color(0.07, 0.10, 0.16, 0.65)
		var border := Palette.EMERALD if lit else Palette.PANEL_BORDER
		_canvas.draw_rect(r, fill, true)
		_canvas.draw_rect(r, border, false, 1.8 if lit else 1.0)
		Palette.draw_text(_canvas, Palette.font_bold if lit else Palette.font_ui, r.position + Vector2(10, r.size.y * 0.60), str(REASONING_STEPS[i]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if lit else Palette.TEXT_DIM)

	# --- Right: Log-Linear Accuracy Curve vs Test-Time Budget ---
	var rx := split_x + 12.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 推理算力 vs 诊断准确率曲线", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var cr := Rect2(rx, 44.0, rw, sz.y - 84.0)
	_canvas.draw_rect(cr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cr, Palette.PANEL_BORDER, false, 1.4)

	var plot := Rect2(cr.position.x + 40.0, cr.position.y + 22.0, cr.size.x - 58.0, cr.size.y - 58.0)
	for g in range(5):
		var gy := plot.position.y + float(g) / 4.0 * plot.size.y
		_canvas.draw_line(Vector2(plot.position.x, gy), Vector2(plot.position.x + plot.size.x, gy), Palette.GRID_DIM, 1.0)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cr.position.x + 6, gy + 4), "%d%%" % (100 - g * 15), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	var budgets := [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
	for b_i in range(budgets.size()):
		var bx := plot.position.x + float(b_i) / 6.0 * plot.size.x
		Palette.draw_text(_canvas, Palette.font_math, Vector2(bx - 10, plot.position.y + plot.size.y + 16), "%d×" % int(budgets[b_i]), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	var colors := [Palette.TEXT_MUTED, Palette.CYAN, Palette.EMERALD]
	for kind in range(3):
		var pts := PackedVector2Array()
		for s in range(25):
			var frac := float(s) / 24.0
			var b := pow(2.0, frac * 6.0)
			var acc := _test_time_acc(b, kind)
			var fy := clampf((acc - 0.40) / 0.60, 0.0, 1.0)
			pts.append(Vector2(plot.position.x + frac * plot.size.x, plot.position.y + (1.0 - fy) * plot.size.y))
		Palette.draw_glow_polyline(_canvas, pts, colors[kind], 2.4 if kind > 0 else 1.6, 0.25)

	# Current budget vertical line & glowing dots
	var cur_frac := clampf((log(maxf(_think_budget, 1.0)) / log(2.0)) / 6.0, 0.0, 1.0)
	var cur_x := plot.position.x + cur_frac * plot.size.x
	_canvas.draw_line(Vector2(cur_x, plot.position.y), Vector2(cur_x, plot.position.y + plot.size.y), Palette.GOLD, 1.6, true)
	for kind in range(1, 3):
		var acc := _test_time_acc(_think_budget, kind)
		var fy := clampf((acc - 0.40) / 0.60, 0.0, 1.0)
		var pt := Vector2(cur_x, plot.position.y + (1.0 - fy) * plot.size.y)
		Palette.draw_glow_dot(_canvas, pt, 6.0, colors[kind])

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(cr.position.x + 12, cr.position.y + cr.size.y + 18), "灰=直觉快答   青=慢思考 CoT   绿=CoT+复核投票", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MAIN)
