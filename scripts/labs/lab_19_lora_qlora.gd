extends LabBase
## Lab 4.3: LoRA Low-Rank Adaptation & Weight Quantization / QLoRA Local Deployment
## Mode 0: Frozen W_0 + trainable (alpha/r)*B*A low-rank bottleneck & trainable param ratio
## Mode 1: FP16 -> INT8 -> INT4(NF4) -> INT2 quantization grid error & hospital GPU VRAM fit

enum Mode { LORA, QUANT }

const RANKS: Array = [1, 2, 4, 8, 16, 32, 64]
const D_MODEL := 4096

const QUANT_MODES: Array = [
	{"name": "FP16",      "bits": 16, "levels": 64, "mse": 0.00001, "ppl_delta": 0.00, "col": Palette.CYAN},
	{"name": "INT8",      "bits": 8,  "levels": 24, "mse": 0.00045, "ppl_delta": 0.04, "col": Palette.EMERALD},
	{"name": "INT4 / NF4","bits": 4,  "levels": 12, "mse": 0.00420, "ppl_delta": 0.18, "col": Palette.GOLD},
	{"name": "INT2",      "bits": 2,  "levels": 4,  "mse": 0.08500, "ppl_delta": 4.80, "col": Palette.CORAL},
]

const MODEL_SIZES: Array = [
	{"name": "7B 医学模型",  "b": 7.0},
	{"name": "14B 医学模型", "b": 14.0},
	{"name": "32B 医学模型", "b": 32.0},
	{"name": "70B 旗舰模型", "b": 70.0},
]

var _mode: int = Mode.LORA
var _rank_idx: int = 3   # r = 8
var _alpha: float = 16.0
var _quant_idx: int = 2  # INT4 / NF4
var _pulse: float = 0.0

var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _lora_box: Control
var _rank_opt: OptionButton
var _alpha_slider: HSlider
var _alpha_val_lbl: Label
var _quant_box: Control
var _quant_opt: OptionButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_19"


func get_lab_title() -> String:
	return "4.3 LoRA 低秩微调与量化部署 · 医学专科高效适配"


func _ready() -> void:
	_build_ui()
	_update_formula()
	_update_status()


func _cur_rank() -> int:
	return int(RANKS[_rank_idx])


func _trainable_pct() -> float:
	var r := float(_cur_rank())
	return 100.0 * (2.0 * r * float(D_MODEL)) / (float(D_MODEL) * float(D_MODEL))


func _lora_med_acc(r: int) -> float:
	# Saturating adaptation curve showing r=8..16 already achieves ~98% of full fine-tuning
	return clampf(0.71 + 0.21 * (1.0 - exp(-float(r) / 5.5)), 0.71, 0.925)


func _vram_gb(params_b: float, bits: int) -> float:
	# Weights + ~18% KV/activation overhead
	return params_b * (float(bits) / 8.0) * 1.18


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
		"微调与部署模式",
		Palette.CYAN,
		"低成本定制医院大模型",
		"全量微调 70B 模型需要数十张顶级算力卡；LoRA + 4-bit 量化让单卡即可定制专科模型。",
		"[b][color=#38BDF8]一、LoRA 低秩微调[/color][/b]\n" +
		"把庞大的通用权重 W_0 完全冻结，仅在旁路并联两片极薄的低秩矩阵 A 和 B（秩 r ≪ d）。\n" +
		"训练启动时 [color=#34D399]B 全零初始化[/color]，保证 ΔW = BA = 0，不破坏基座原有能力；部署时直接合并回 W_0，[b]推理零额外延迟[/b]！\n\n" +
		"[b][color=#FBBF24]二、量化与 QLoRA[/color][/b]\n" +
		"把 16-bit 浮点权重压缩为 4-bit 离散刻度（NF4），显存立降 4 倍，让医院本地单卡即可私有化运行 32B/70B 医学大模型。"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① LoRA 低秩矩阵分解", Mode.LORA)
	_mode_opt.add_item("② 权重量化与 QLoRA 显存", Mode.QUANT)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_lora_box.visible = (_mode == Mode.LORA)
		_quant_box.visible = (_mode == Mode.QUANT)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# LoRA controls
	_lora_box = VBoxContainer.new()
	_lora_box.add_theme_constant_override("separation", 8)
	col.add_child(_lora_box)

	_lora_box.add_child(Palette.make_section_header(
		"低秩瓶颈维度 r",
		Palette.GOLD,
		"秩 r 的容量与开销权衡",
		"r 越小越省显存，r=8~16 往往已能覆盖 98% 的医学专科适应收益。",
		"[b][color=#FBBF24]内在低秩假说[/color][/b]\n" +
		"虽然 W_0 是 4096×4096（1678 万参数），但从通用语料迁移到临床病历所需的权重变化 ΔW 落在极低维子空间里。用 r=8 只需 0.39% 可训练参数即可逼近全量微调效果。"
	))

	_rank_opt = Palette.make_option_button()
	for i in range(RANKS.size()):
		_rank_opt.add_item("r = %d" % int(RANKS[i]), i)
	_rank_opt.selected = _rank_idx
	_rank_opt.item_selected.connect(func(idx: int) -> void:
		_rank_idx = idx
		_update_formula()
		_update_status()
		pulse_symbol("ba", 0.55)
		_canvas.queue_redraw()
	)
	_lora_box.add_child(_rank_opt)

	var ah: Dictionary = Palette.make_param_header(
		"缩放系数 α",
		Palette.EMERALD,
		"LoRA 缩放比例 α / r",
		"调节低秩旁路相对于主干权重 W_0 的更新步幅。",
		"[b][color=#34D399]为什么乘以 α/r？[/color][/b]\n当改变秩 r 时，按 α/r 缩放可保持输出幅度稳定，避免每次调 r 都要重新搜索学习率。"
	)
	_lora_box.add_child(ah["row"])
	_alpha_val_lbl = ah["value_label"]
	_alpha_val_lbl.text = "16"

	_alpha_slider = HSlider.new()
	_alpha_slider.min_value = 4.0
	_alpha_slider.max_value = 64.0
	_alpha_slider.step = 4.0
	_alpha_slider.value = _alpha
	_alpha_slider.value_changed.connect(func(v: float) -> void:
		_alpha = v
		_alpha_val_lbl.text = "%d" % int(v)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_lora_box.add_child(_alpha_slider)

	# Quant controls
	_quant_box = VBoxContainer.new()
	_quant_box.add_theme_constant_override("separation", 6)
	_quant_box.visible = false
	col.add_child(_quant_box)

	_quant_box.add_child(Palette.make_section_header(
		"权重量化精度",
		Palette.GOLD,
		"FP16 → INT8 → INT4/NF4 → INT2",
		"将连续浮点权重映射到有限离散格点，观察精度损失与显存大幅压缩。",
		"[b][color=#FBBF24]NF4（NormalFloat 4-bit）为何神奇？[/color][/b]\n" +
		"神经网络权重近似正态分布，绝大多数集中在 0 附近。NF4 把 16 个量化刻度按正态分位数非均匀分布（中间密、两端疏），在 4-bit 下几乎无损保留大模型推理能力；而压到 INT2 仅剩 4 个刻度时模型会迅速退化。"
	))

	_quant_opt = Palette.make_option_button()
	for i in range(QUANT_MODES.size()):
		_quant_opt.add_item(str(QUANT_MODES[i]["name"]), i)
	_quant_opt.selected = _quant_idx
	_quant_opt.item_selected.connect(func(idx: int) -> void:
		_quant_idx = idx
		_update_formula()
		_update_status()
		pulse_symbol("q", 0.55)
		_canvas.queue_redraw()
	)
	_quant_box.add_child(_quant_opt)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "切换下一档"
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
		_auto_timer += delta
		var interval := 1.15 if _mode == Mode.LORA else 1.5
		if _auto_timer >= interval:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.LORA:
		_rank_idx = (_rank_idx + 1) % RANKS.size()
		_rank_opt.selected = _rank_idx
		pulse_symbol("ba", 0.55)
	else:
		_quant_idx = (_quant_idx + 1) % QUANT_MODES.size()
		_quant_opt.selected = _quant_idx
		pulse_symbol("q", 0.55)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_rank_idx = 3
	_rank_opt.selected = 3
	_alpha = 16.0
	_alpha_slider.set_value_no_signal(16.0)
	_alpha_val_lbl.text = "16"
	_quant_idx = 2
	_quant_opt.selected = 2
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.LORA:
		var r := _cur_rank()
		var pct := _trainable_pct()
		var comp := 100.0 / maxf(pct, 0.001)
		var acc := _lora_med_acc(r) * 100.0
		_status_lbl.text = "单层冻结 W_0：16.78M 参数\n可训练 A+B（r=%d）：%.1fK 参数（仅 %.2f%%）\n参数压缩倍率：%.0f×\n模拟临床微调准确率：%.1f%%（全量 92.5%%）" % [
			r, float(2 * r * D_MODEL) / 1000.0, pct, comp, acc
		]
	else:
		var q: Dictionary = QUANT_MODES[_quant_idx]
		var bits: int = int(q["bits"])
		var v7 := _vram_gb(7.0, bits)
		var v70 := _vram_gb(70.0, bits)
		_status_lbl.text = "精度：%s（%d-bit）\n量化均方误差 MSE：%.5f  |  ΔPPL：+%.2f\n7B 显存：%.1f GB  |  70B 显存：%.1f GB\n%s" % [
			q["name"], bits, float(q["mse"]), float(q["ppl_delta"]), v7, v70,
			"警告：2-bit 阶梯过粗，医学推理严重失真！" if bits <= 2 else "满足医院私有化低成本部署需求。"
		]


func _update_formula() -> void:
	if _mode == Mode.LORA:
		var r := _cur_rank()
		var tokens: Array = [
			{"key": "h", "text": "h = W_0·x + ", "color": Palette.HEX_CYAN},
			{"key": "sc", "text": "(α / r)", "color": Palette.HEX_GOLD},
			{"key": "ba", "text": "·(B·A)·x", "color": Palette.HEX_EMERALD},
			{"key": "dim", "text": ",   B∈R^{d×r}, A∈R^{r×d}", "color": Palette.HEX_TEXT},
		]
		var sub := "d = %d  |  r = %d  |  alpha/r = %.2f  |  Trainable = %.2f%%" % [
			D_MODEL, r, _alpha / float(r), _trainable_pct()
		]
		var detail := "[b][color=#38BDF8]一、为何把 B 初始化为全 0？[/color][/b]\n" + \
			"A 用随机高斯初始化、B 用全 0 初始化，保证第 0 步 ΔW = B·A = 0，基座模型初始输出丝毫不受扰动，随后梯度顺着 A 与 B 平滑注入临床知识。\n\n" + \
			"[b][color=#34D399]二、多专科热插拔[/color][/b]\n" + \
			"只需在磁盘存一份冻结的 W_0，再分别训练放射科、病理科、检验科 3 份仅几十 MB 的 (A, B) 适配器，线上随时切换！"
		emit_formula("LoRA · 低秩旁路分解", tokens, sub, "", "冻结预训练主干 W_0，仅训练极薄低秩矩阵 A 和 B。", detail)
	else:
		var q: Dictionary = QUANT_MODES[_quant_idx]
		var bits: int = int(q["bits"])
		var tokens: Array = [
			{"key": "q", "text": "W_q = round(W / s),    ", "color": Palette.HEX_GOLD},
			{"key": "dq", "text": "W_hat = s · W_q,    ", "color": Palette.HEX_CYAN},
			{"key": "mem", "text": "VRAM ≈ (b / 8) · N_params", "color": Palette.HEX_EMERALD},
		]
		var sub := "Precision = %s (%d-bit)  |  MSE = %.5f  |  70B VRAM = %.1f GB" % [
			q["name"], bits, float(q["mse"]), _vram_gb(70.0, bits)
		]
		var detail := "[b][color=#FBBF24]QLoRA = 4-bit 冻结基座 + 16-bit LoRA 旁路[/color][/b]\n" + \
			"主干权重以 4-bit NF4 压缩存在显存里，前向计算时按块即时反量化为 BF16 与高精度 LoRA 旁路相加，从而用单张 48GB 显卡微调 65B~70B 大模型。"
		emit_formula("Quantization · 离散量化与 QLoRA", tokens, sub, "", "将连续权重映射到 2^b 个离散刻度，以极小精度代价换取 4× 显存压缩。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.LORA:
		_draw_lora(sz)
	else:
		_draw_quant(sz)


func _draw_lora(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.62

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 冻结主干 W_0 + 可训练低秩旁路 B·A（推理可直接合并，零延迟）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var left_cx := split_x * 0.50
	var in_r := Rect2(left_cx - 75.0, sz.y - 54.0, 150.0, 32.0)
	var out_r := Rect2(left_cx - 85.0, 44.0, 170.0, 32.0)
	var mid_y := (in_r.position.y + out_r.position.y + out_r.size.y) * 0.5

	# Input & Output boxes
	_canvas.draw_rect(in_r, Color(0.10, 0.16, 0.28, 0.94), true)
	_canvas.draw_rect(in_r, Palette.CYAN, false, 1.5)
	Palette.draw_text(_canvas, Palette.font_bold, in_r.position + Vector2(28, 21), "输入向量 x ∈ R^d", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)

	_canvas.draw_rect(out_r, Color(0.10, 0.24, 0.22, 0.94), true)
	_canvas.draw_rect(out_r, Palette.EMERALD, false, 1.6)
	Palette.draw_text(_canvas, Palette.font_bold, out_r.position + Vector2(12, 21), "h = W_0·x + (α/r)BA·x", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)

	# Left branch: Giant Frozen W_0
	var w0_sz := minf(split_x * 0.34, 155.0)
	var w0_r := Rect2(pad + 24.0, mid_y - w0_sz * 0.5, w0_sz, w0_sz)
	_canvas.draw_rect(w0_r, Color(0.08, 0.17, 0.28, 0.92), true)
	_canvas.draw_rect(w0_r, Color(0.40, 0.72, 0.95, 0.85), false, 2.0)
	# Subtle frozen lattice inside W_0
	for k in range(1, 5):
		var gx := w0_r.position.x + w0_sz * float(k) / 5.0
		var gy := w0_r.position.y + w0_sz * float(k) / 5.0
		_canvas.draw_line(Vector2(gx, w0_r.position.y), Vector2(gx, w0_r.position.y + w0_sz), Color(0.35, 0.65, 0.95, 0.16), 1.0)
		_canvas.draw_line(Vector2(w0_r.position.x, gy), Vector2(w0_r.position.x + w0_sz, gy), Color(0.35, 0.65, 0.95, 0.16), 1.0)
	Palette.draw_text(_canvas, Palette.font_bold, w0_r.position + Vector2(18, w0_sz * 0.44), "冻结权重 W_0", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.SKY_LIGHT)
	Palette.draw_text(_canvas, Palette.font_math, w0_r.position + Vector2(24, w0_sz * 0.60), "4096 × 4096", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
	Palette.draw_text(_canvas, Palette.font_ui, w0_r.position + Vector2(26, w0_sz * 0.76), "❄ 锁定不更新", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)

	# Right branch: Thin LoRA Bottleneck A (bottom) -> r -> B (top)
	var r := _cur_rank()
	var neck_w := clampf(16.0 + log(float(r)) / log(2.0) * 14.0, 18.0, 108.0)
	var base_w := minf(split_x * 0.32, 148.0)
	var lora_cx := split_x - base_w * 0.5 - 24.0

	var a_pts := PackedVector2Array([
		Vector2(lora_cx - base_w * 0.5, mid_y + 72.0),
		Vector2(lora_cx + base_w * 0.5, mid_y + 72.0),
		Vector2(lora_cx + neck_w * 0.5, mid_y + 6.0),
		Vector2(lora_cx - neck_w * 0.5, mid_y + 6.0),
	])
	var b_pts := PackedVector2Array([
		Vector2(lora_cx - neck_w * 0.5, mid_y - 6.0),
		Vector2(lora_cx + neck_w * 0.5, mid_y - 6.0),
		Vector2(lora_cx + base_w * 0.5, mid_y - 72.0),
		Vector2(lora_cx - base_w * 0.5, mid_y - 72.0),
	])
	_canvas.draw_colored_polygon(a_pts, Color(0.40, 0.28, 0.08, 0.92))
	_canvas.draw_polyline(PackedVector2Array([a_pts[0], a_pts[1], a_pts[2], a_pts[3], a_pts[0]]), Palette.GOLD, 1.8, true)
	_canvas.draw_colored_polygon(b_pts, Color(0.08, 0.34, 0.24, 0.92))
	_canvas.draw_polyline(PackedVector2Array([b_pts[0], b_pts[1], b_pts[2], b_pts[3], b_pts[0]]), Palette.EMERALD, 1.8, true)

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(lora_cx - 40, mid_y + 54), "A (N(0,σ²))", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(lora_cx - 32, mid_y - 46), "B (零初始化)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(lora_cx - 26, mid_y + 4), "r = %d" % r, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)

	# Connecting signal lines with animated pulses
	var t_p := fmod(_pulse * 0.55, 1.0)
	var in_top := Vector2(left_cx, in_r.position.y)
	var out_bot := Vector2(left_cx, out_r.position.y + out_r.size.y)
	var w0_bot := Vector2(w0_r.position.x + w0_sz * 0.5, w0_r.position.y + w0_sz)
	var w0_top := Vector2(w0_r.position.x + w0_sz * 0.5, w0_r.position.y)
	var a_bot := Vector2(lora_cx, mid_y + 72.0)
	var b_top := Vector2(lora_cx, mid_y - 72.0)

	Palette.draw_glow_line(_canvas, in_top, w0_bot, Palette.CYAN, 1.8)
	Palette.draw_glow_line(_canvas, w0_top, out_bot, Palette.CYAN, 1.8)
	Palette.draw_glow_line(_canvas, in_top, a_bot, Palette.GOLD, 2.0)
	Palette.draw_glow_line(_canvas, b_top, out_bot, Palette.EMERALD, 2.0)
	Palette.draw_glow_dot(_canvas, in_top.lerp(a_bot, t_p), 4.5, Palette.GOLD)
	Palette.draw_glow_dot(_canvas, b_top.lerp(out_bot, t_p), 4.5, Palette.EMERALD)

	# Divider
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# Right panel: Rank vs Adaptation Curve & Trainable Params
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 秩 r 与微调收益曲线", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var cr := Rect2(rx, 42.0, rw, sz.y * 0.48)
	_canvas.draw_rect(cr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cr, Palette.PANEL_BORDER, false, 1.4)

	var plot := Rect2(cr.position.x + 36.0, cr.position.y + 20.0, cr.size.x - 50.0, cr.size.y - 50.0)
	# Full FT baseline line (92.5%)
	var full_y := plot.position.y + (1.0 - (0.925 - 0.65) / 0.35) * plot.size.y
	_canvas.draw_line(Vector2(plot.position.x, full_y), Vector2(plot.position.x + plot.size.x, full_y), Palette.CORAL, 1.4, true)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(plot.position.x + 6, full_y - 5), "全量微调上限 92.5%", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL)

	var pts := PackedVector2Array()
	for i in range(RANKS.size()):
		var rv: int = int(RANKS[i])
		var acc := _lora_med_acc(rv)
		var px := plot.position.x + float(i) / float(RANKS.size() - 1) * plot.size.x
		var py := plot.position.y + (1.0 - (acc - 0.65) / 0.35) * plot.size.y
		pts.append(Vector2(px, py))
		Palette.draw_text(_canvas, Palette.font_math, Vector2(px - 8, plot.position.y + plot.size.y + 16), str(rv), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD if i == _rank_idx else Palette.TEXT_MUTED)
	Palette.draw_glow_polyline(_canvas, pts, Palette.EMERALD, 2.4, 0.25)
	Palette.draw_glow_dot(_canvas, pts[_rank_idx], 6.5, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, pts[_rank_idx] + Vector2(-22, -12), "%.1f%%" % (_lora_med_acc(r) * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)

	# Bottom Right: Trainable Parameter Comparison
	var br_y := cr.position.y + cr.size.y + 16.0
	var br := Rect2(rx, br_y, rw, sz.y - br_y - 14.0)
	_canvas.draw_rect(br, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(br, Palette.PANEL_BORDER, false, 1.4)
	Palette.draw_text(_canvas, Palette.font_bold, br.position + Vector2(10, 22), "③ 可训练参数量占比", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var bw := br.size.x - 24.0
	Palette.draw_text(_canvas, Palette.font_ui, br.position + Vector2(12, 46), "全量微调：100% 参数 + 巨额优化器状态", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)
	_canvas.draw_rect(Rect2(br.position.x + 12, br.position.y + 52, bw, 16.0), Palette.CORAL, true)

	var pct := _trainable_pct()
	Palette.draw_text(_canvas, Palette.font_ui, br.position + Vector2(12, 90), "LoRA (r=%d)：仅 %.2f%%（省 %.0f× 参数）" % [r, pct, 100.0 / maxf(pct, 0.01)], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
	_canvas.draw_rect(Rect2(br.position.x + 12, br.position.y + 96, bw, 16.0), Color(0.12, 0.16, 0.24, 0.9), true)
	_canvas.draw_rect(Rect2(br.position.x + 12, br.position.y + 96, maxf(6.0, bw * (pct / 100.0)), 16.0), Palette.EMERALD, true)


func _draw_quant(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.52
	var q: Dictionary = QUANT_MODES[_quant_idx]
	var bits: int = int(q["bits"])
	var levels: int = int(q["levels"])
	var qcol: Color = q["col"]

	# --- Left: Continuous Weight Distribution vs Quantized Staircase ---
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 权重分布离散化：%s（%d 级代表刻度）" % [q["name"], levels], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, qcol)

	var pr := Rect2(pad, 42.0, split_x - pad * 2.0, sz.y - 68.0)
	_canvas.draw_rect(pr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(pr, Palette.PANEL_BORDER, false, 1.4)

	var gx0 := pr.position.x + 22.0
	var gw := pr.size.x - 44.0
	var gy_bot := pr.position.y + pr.size.y - 44.0
	var gh := pr.size.y - 84.0

	# Draw smooth Gaussian continuous weights (cyan)
	var bell := PackedVector2Array()
	for s in range(81):
		var x_val := -3.0 + 6.0 * float(s) / 80.0
		var y_val := exp(-0.5 * x_val * x_val)
		bell.append(Vector2(gx0 + float(s) / 80.0 * gw, gy_bot - y_val * gh))
	Palette.draw_glow_polyline(_canvas, bell, Palette.CYAN, 2.0, 0.22)

	# Draw quantized discrete bins / staircase
	var step_w := gw / float(levels)
	for i in range(levels):
		var frac := (float(i) + 0.5) / float(levels)
		var x_val := -3.0 + 6.0 * frac
		var y_val := exp(-0.5 * x_val * x_val)
		var bx := gx0 + float(i) * step_w
		var bh := y_val * gh
		_canvas.draw_rect(Rect2(bx + 1.0, gy_bot - bh, maxf(2.0, step_w - 2.0), bh), Color(qcol.r, qcol.g, qcol.b, 0.35), true)
		_canvas.draw_line(Vector2(bx, gy_bot - bh), Vector2(bx + step_w, gy_bot - bh), qcol, 2.0)

	Palette.draw_text(_canvas, Palette.font_math, Vector2(gx0, gy_bot + 18), "量化均方误差 MSE = %.5f    |    困惑度增量 ΔPPL = +%.2f" % [float(q["mse"]), float(q["ppl_delta"])], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, qcol)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(gx0, gy_bot + 36), "青线=原始连续权重   彩阶=量化后离散格点", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	# --- Right: Hospital Local GPU VRAM Fit Chart ---
	var rx := split_x + 12.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 医院私有化单卡显存适配（%s）" % q["name"], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)

	var vr := Rect2(rx, 42.0, rw, sz.y - 68.0)
	_canvas.draw_rect(vr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(vr, Palette.PANEL_BORDER, false, 1.4)

	var max_gb := 170.0
	var bar_x := vr.position.x + 14.0
	var bar_max_w := vr.size.x - 28.0

	# Reference GPU vertical lines: 24GB (RTX 4090) & 80GB (A100/H100)
	var x24 := bar_x + (24.0 / max_gb) * bar_max_w
	var x80 := bar_x + (80.0 / max_gb) * bar_max_w
	_canvas.draw_line(Vector2(x24, vr.position.y + 24), Vector2(x24, vr.position.y + vr.size.y - 20), Palette.EMERALD, 1.5, true)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(x24 - 16, vr.position.y + 18), "24G单卡", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)
	_canvas.draw_line(Vector2(x80, vr.position.y + 24), Vector2(x80, vr.position.y + vr.size.y - 20), Palette.GOLD, 1.5, true)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(x80 - 16, vr.position.y + 18), "80G单卡", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	var row_h := (vr.size.y - 54.0) / float(MODEL_SIZES.size())
	for i in range(MODEL_SIZES.size()):
		var ms: Dictionary = MODEL_SIZES[i]
		var gb := _vram_gb(float(ms["b"]), bits)
		var ry := vr.position.y + 38.0 + float(i) * row_h
		var fit_col := Palette.EMERALD if gb <= 24.0 else (Palette.GOLD if gb <= 80.0 else Palette.CORAL)
		var fit_tag := "24G可跑" if gb <= 24.0 else ("80G单卡可跑" if gb <= 80.0 else "需多卡集群")
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(bar_x, ry + 10), "%s   ·   %.1f GB (%s)" % [ms["name"], gb, fit_tag], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, fit_col)
		var bw := clampf(gb / max_gb, 0.03, 1.0) * bar_max_w
		_canvas.draw_rect(Rect2(bar_x, ry + 18, bw, 18.0), fit_col, true)
