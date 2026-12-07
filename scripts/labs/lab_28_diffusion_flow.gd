extends LabBase
## Lab 5.6: Diffusion Models, CFG Guidance, DiT & Flow Matching
## Mode 0: DDPM Forward Noising <-> Reverse Denoising on medical lesion + CFG strength w
## Mode 1: Curved SDE Diffusion (DDPM) vs Straight ODE Flow Matching (SD3 / Flux / DiT) trajectories

enum Mode { DDPM_CFG, FLOW_DIT }

const G := 16
const CONDITIONS: Array = [
	{"name": "条件 A · 实性毛刺结节", "kind": 0},
	{"name": "条件 B · 环形空洞病灶", "kind": 1},
]

var _mode: int = Mode.DDPM_CFG
var _cond_idx: int = 0
var _t_step: int = 35       # 0 (clean) .. 100 (pure Gaussian noise)
var _cfg_w: float = 5.0     # 1.0 .. 10.0 Classifier-Free Guidance strength
var _nfe_steps: int = 8     # 4 .. 50 sampling steps for Flow vs DDPM comparison

var _noise_field: PackedFloat64Array = PackedFloat64Array()
var _pulse: float = 0.0
var _auto_demo := false
var _auto_timer := 0.0
var _auto_dir := -1

var _canvas: Control
var _mode_opt: OptionButton
var _ddpm_box: Control
var _cond_opt: OptionButton
var _t_slider: HSlider
var _t_lbl: Label
var _cfg_slider: HSlider
var _cfg_lbl: Label
var _flow_box: Control
var _nfe_slider: HSlider
var _nfe_lbl: Label
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_28"


func get_lab_title() -> String:
	return "5.6 扩散与流匹配：DDPM / CFG / DiT · 生成模型终章"


func _ready() -> void:
	_init_noise()
	_build_ui()
	_update_formula()
	_update_status()


func _init_noise() -> void:
	_noise_field.resize(G * G)
	var rng := RandomNumberGenerator.new()
	rng.seed = 202656
	for i in range(G * G):
		_noise_field[i] = clampf(rng.randfn(0.0, 0.35), -0.95, 0.95)


func _alpha_bar(t: int) -> float:
	# Smooth cosine noise schedule alpha_bar(t) in [0.005, 1.0]
	var f := clampf(float(t) / 100.0, 0.0, 1.0)
	var c := cos(f * PI * 0.5)
	return clampf(c * c, 0.004, 1.0)


func _clean_pixel(r: int, c: int, kind: int) -> float:
	var u := (float(c) + 0.5) / float(G) - 0.5
	var v := (float(r) + 0.5) / float(G) - 0.5
	var d := sqrt(u * u + v * v)
	if kind == 0:
		# Solid spiculated nodule
		var ang := atan2(v, u)
		var rad := 0.24 + 0.05 * cos(ang * 5.0)
		return clampf(exp(-pow(d / rad, 2.6)), 0.05, 1.0)
	else:
		# Cavitary ring lesion (hollow center)
		var ring := exp(-pow((d - 0.24) / 0.075, 2.0))
		return clampf(0.08 + 0.92 * ring, 0.05, 1.0)


func _ddpm_quality(nfe: int) -> float:
	return clampf(0.32 + 0.64 * (1.0 - exp(-float(nfe) / 18.0)), 0.32, 0.96)


func _flow_quality(nfe: int) -> float:
	return clampf(0.58 + 0.39 * (1.0 - exp(-float(nfe) / 3.8)), 0.58, 0.97)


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
		"扩散与流匹配模式",
		Palette.CYAN,
		"从 VAE/GAN 到现代扩散与流匹配",
		"告别 GAN 难训塌缩与 VAE 模糊：扩散模型通过多步预测噪声稳健生成高保真医学合成影像。",
		"[b][color=#38BDF8]一、DDPM 与 CFG 引导[/color][/b]\n" +
		"前向过程把清晰影像一步步撒成纯高斯噪声；反向过程训练网络（U-Net 或 DiT）每步减去预测噪声 ε_θ。通过 [color=#FBBF24]CFG 引导强度 w[/color] 放大「有条件 vs 无条件」差值，即可精准控制生成的病灶形态！\n\n" +
		"[b][color=#34D399]二、DiT 与 Flow Matching（SD3 / Flux / Sora）[/color][/b]\n" +
		"传统扩散沿弯折随机曲线采样，往往需 50 步；流匹配直接学噪声到数据的直线速度场 v_θ(x_t, t)，仅需 4~8 步就能直线抵达清晰影像！"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① DDPM 逐步去噪与 CFG 引导", Mode.DDPM_CFG)
	_mode_opt.add_item("② DiT 与 Flow Matching 直线流", Mode.FLOW_DIT)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_ddpm_box.visible = (_mode == Mode.DDPM_CFG)
		_flow_box.visible = (_mode == Mode.FLOW_DIT)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# DDPM controls
	_ddpm_box = VBoxContainer.new()
	_ddpm_box.add_theme_constant_override("separation", 6)
	col.add_child(_ddpm_box)

	_cond_opt = Palette.make_option_button()
	for i in range(CONDITIONS.size()):
		_cond_opt.add_item(str(CONDITIONS[i]["name"]), i)
	_cond_opt.selected = _cond_idx
	_cond_opt.item_selected.connect(func(idx: int) -> void:
		_cond_idx = idx
		_update_status()
		_canvas.queue_redraw()
	)
	_ddpm_box.add_child(_cond_opt)

	var th: Dictionary = Palette.make_param_header(
		"扩散时间步 t",
		Palette.CYAN,
		"前向加噪 ↔ 反向去噪",
		"t=0 为清晰原图，t=100 为纯随机雪花噪点；反向生成就是从 100 逐步走回 0。",
		"真实模型用余弦调度控制信噪比 ᾱ_t，避免噪声在早期加得太猛。"
	)
	_ddpm_box.add_child(th["row"])
	_t_lbl = th["value_label"]
	_t_lbl.text = "t = 35"

	_t_slider = HSlider.new()
	_t_slider.min_value = 0.0
	_t_slider.max_value = 100.0
	_t_slider.step = 2.0
	_t_slider.value = float(_t_step)
	_t_slider.value_changed.connect(func(v: float) -> void:
		_t_step = int(v)
		_t_lbl.text = "t = %d" % _t_step
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_ddpm_box.add_child(_t_slider)

	var ch: Dictionary = Palette.make_param_header(
		"CFG 引导强度 w",
		Palette.GOLD,
		"Classifier-Free Guidance",
		"w=1 为无引导（模糊不贴题）；w=4~6 最清晰；w>8 会出现过曝伪影。",
		"ε̃ = ε_uncond + w·(ε_cond - ε_uncond)：把预测方向朝文本/病种条件方向外推 w 倍！"
	)
	_ddpm_box.add_child(ch["row"])
	_cfg_lbl = ch["value_label"]
	_cfg_lbl.text = "5.0"

	_cfg_slider = HSlider.new()
	_cfg_slider.min_value = 1.0
	_cfg_slider.max_value = 10.0
	_cfg_slider.step = 0.5
	_cfg_slider.value = _cfg_w
	_cfg_slider.value_changed.connect(func(v: float) -> void:
		_cfg_w = v
		_cfg_lbl.text = "%.1f" % v
		_update_formula()
		_update_status()
		pulse_symbol("cfg", 0.45)
		_canvas.queue_redraw()
	)
	_ddpm_box.add_child(_cfg_slider)

	# Flow Matching controls
	_flow_box = VBoxContainer.new()
	_flow_box.add_theme_constant_override("separation", 6)
	_flow_box.visible = false
	col.add_child(_flow_box)

	var nh: Dictionary = Palette.make_param_header(
		"采样步数 NFE",
		Palette.EMERALD,
		"少步采样决定生成速度",
		"把 NFE 降到 4~8 步，直观对比弯折 DDPM 退化模糊 vs Flow Matching 直线依然清晰！",
		"Flow Matching 学习从噪声 x_0 到目标图 x_1 的匀速直线速度场，极大减少欧拉积分误差。"
	)
	_flow_box.add_child(nh["row"])
	_nfe_lbl = nh["value_label"]
	_nfe_lbl.text = "8 步"

	_nfe_slider = HSlider.new()
	_nfe_slider.min_value = 4.0
	_nfe_slider.max_value = 50.0
	_nfe_slider.step = 2.0
	_nfe_slider.value = float(_nfe_steps)
	_nfe_slider.value_changed.connect(func(v: float) -> void:
		_nfe_steps = int(v)
		_nfe_lbl.text = "%d 步" % _nfe_steps
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_flow_box.add_child(_nfe_slider)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "去噪一步"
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
		if _mode == Mode.DDPM_CFG:
			if _auto_timer >= 0.12:
				_auto_timer = 0.0
				_t_step += _auto_dir * 4
				if _t_step <= 0:
					_t_step = 0
					_auto_dir = 1
				elif _t_step >= 100:
					_t_step = 100
					_auto_dir = -1
				_t_slider.set_value_no_signal(float(_t_step))
				_t_lbl.text = "t = %d" % _t_step
				_update_formula()
				_update_status()
		else:
			if _auto_timer >= 0.45:
				_auto_timer = 0.0
				_nfe_steps += 4
				if _nfe_steps > 50:
					_nfe_steps = 4
				_nfe_slider.set_value_no_signal(float(_nfe_steps))
				_nfe_lbl.text = "%d 步" % _nfe_steps
				_update_formula()
				_update_status()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.DDPM_CFG:
		_t_step = 100 if _t_step <= 0 else maxi(0, _t_step - 16)
		_t_slider.set_value_no_signal(float(_t_step))
		_t_lbl.text = "t = %d" % _t_step
	else:
		var stops := [4, 8, 20, 50]
		var nxt := 4
		for s: int in stops:
			if s > _nfe_steps:
				nxt = s
				break
		_nfe_steps = nxt
		_nfe_slider.set_value_no_signal(float(_nfe_steps))
		_nfe_lbl.text = "%d 步" % _nfe_steps
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_t_step = 35
	_t_slider.set_value_no_signal(35.0)
	_t_lbl.text = "t = 35"
	_cfg_w = 5.0
	_cfg_slider.set_value_no_signal(5.0)
	_cfg_lbl.text = "5.0"
	_nfe_steps = 8
	_nfe_slider.set_value_no_signal(8.0)
	_nfe_lbl.text = "8 步"
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.DDPM_CFG:
		var ab := _alpha_bar(_t_step)
		var cfg_note := "CFG 适中：病灶边缘清晰自然。"
		if _cfg_w < 2.5:
			cfg_note = "CFG 过弱：条件引导不足，形态发糊。"
		elif _cfg_w > 7.5:
			cfg_note = "⚠ CFG 过强：对比度过曝、出现人工伪影！"
		_status_lbl.text = "时间步 t = %d / 100（保留信号 √ᾱ_t = %.2f）\n噪声占比 √(1-ᾱ_t) = %.2f\n%s" % [
			_t_step, sqrt(ab), sqrt(1.0 - ab), cfg_note
		]
	else:
		var q_d := _ddpm_quality(_nfe_steps) * 100.0
		var q_f := _flow_quality(_nfe_steps) * 100.0
		_status_lbl.text = "采样步数 NFE = %d 步\n传统 DDPM（弯折路径）保真度：%.1f%%\nFlow Matching（直线路径）保真度：%.1f%%\nDiT 已用 Transformer 全面取代 U-Net 成为新主干。" % [
			_nfe_steps, q_d, q_f
		]


func _update_formula() -> void:
	if _mode == Mode.DDPM_CFG:
		var ab := _alpha_bar(_t_step)
		var tokens: Array = [
			{"key": "xt", "text": "x_t = √ᾱ_t·x_0 + √(1-ᾱ_t)·ε,   ", "color": Palette.HEX_CYAN},
			{"key": "cfg", "text": "ε_cfg = ε_∅ + w·(ε_c - ε_∅)", "color": Palette.HEX_GOLD},
		]
		var sub := "t = %d  |  sqrt(alpha_bar) = %.2f  |  CFG w = %.1f" % [_t_step, sqrt(ab), _cfg_w]
		var detail := "[b][color=#38BDF8]一、扩散采样直觉[/color][/b]\n" + \
			"训练只需一步把原图 x_0 加上强度已知的高斯噪声 ε，让网络学会把 ε 猜出来；生成时从 t=T 纯噪声出发，反复减去预测噪声即可雕刻出逼真医学影像。\n\n" + \
			"[b][color=#FBBF24]二、CFG 引导[/color][/b]\n" + \
			"将「有条件预测 ε_c」与「无条件预测 ε_∅」的差值放大 w 倍，决定生成结果多严格地服从病种文本描述。"
		emit_formula("DDPM & CFG · 扩散去噪与条件引导", tokens, sub, "", "通过预测每步高斯噪声实现稳健图像生成，并用 CFG 强度 w 精细控形。", detail)
	else:
		var tokens: Array = [
			{"key": "lin", "text": "x_t = (1-t)·x_0 + t·x_1,    ", "color": Palette.HEX_EMERALD},
			{"key": "vel", "text": "L_FM = ||v_θ(x_t, t) - (x_1 - x_0)||^2", "color": Palette.HEX_GOLD},
		]
		var sub := "NFE = %d steps  |  DDPM = %.1f%%  vs  Flow Matching = %.1f%%" % [
			_nfe_steps, _ddpm_quality(_nfe_steps) * 100.0, _flow_quality(_nfe_steps) * 100.0
		]
		var detail := "[b][color=#34D399]为什么 SD3 / Flux / Sora 全面转向 DiT + Flow Matching？[/color][/b]\n" + \
			"1. [b]DiT（Diffusion Transformer）[/b]：把 5.1 节的 ViT Patchify 引入潜空间去噪，彻底摆脱 CNN U-Net 瓶颈，完美遵循 Scaling Laws。\n" + \
			"2. [b]Flow Matching（流匹配）[/b]：把弯弯曲曲的随机扩散路径拉直为笔直的最短传输路径 x_1 - x_0，大步长积分也不跑偏，4~8 步即出高清图！"
		emit_formula("Flow Matching & DiT · 直线速度场生成", tokens, sub, "", "直接学习噪声到数据的直线传输速度场，大幅减少采样步数。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.DDPM_CFG:
		_draw_ddpm(sz)
	else:
		_draw_flow(sz)


func _draw_ddpm(sz: Vector2) -> void:
	var pad := 16.0
	var ab := _alpha_bar(_t_step)
	var sa := sqrt(ab)
	var sb := sqrt(1.0 - ab)
	var kind: int = int(CONDITIONS[_cond_idx]["kind"])

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "DDPM 前向加噪 ↔ 反向去噪与 CFG 控形（拖动 t 或开启 ▶ 自动演示观看从雪花雕刻出病灶）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var g_sz := minf((sz.x - pad * 4.0 - 70.0) * 0.5, sz.y - 120.0)
	var gy := 52.0
	var lx := pad + 12.0
	var rx := lx + g_sz + 76.0
	var cell := g_sz / float(G)

	# Left image: Noisy x_t
	for r in range(G):
		for c in range(G):
			var clean := _clean_pixel(r, c, kind)
			var eps := _noise_field[r * G + c]
			var val := clampf(sa * clean + sb * (0.5 + eps), 0.0, 1.0)
			var col := Color(val * 0.85, val * 0.78, val * 0.95, 1.0)
			if val > 0.65 and sa > 0.45:
				col = col.lerp(Palette.CORAL, (val - 0.65) * 1.8)
			_canvas.draw_rect(Rect2(lx + float(c) * cell, gy + float(r) * cell, cell + 0.5, cell + 0.5), col, true)
	_canvas.draw_rect(Rect2(lx, gy, g_sz, g_sz), Palette.CYAN, false, 1.8)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(lx, gy + g_sz + 20.0), "① 当前扩散态 x_t（t = %d）" % _t_step, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	# Arrow between x_t and predicted x_hat_0
	var a0 := Vector2(lx + g_sz + 8.0, gy + g_sz * 0.5)
	var a1 := Vector2(rx - 8.0, gy + g_sz * 0.5)
	Palette.draw_glow_arrow(_canvas, a0, a1, Palette.GOLD, 2.4)
	Palette.draw_text(_canvas, Palette.font_math, a0.lerp(a1, 0.5) + Vector2(-24, -14), "DiT/UNet", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, a0.lerp(a1, 0.5) + Vector2(-20, 18), "w=%.1f" % _cfg_w, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)

	# Right image: Predicted denoised estimate x_hat_0 under current CFG strength w
	var cond_blend := clampf((_cfg_w - 1.0) / 4.0, 0.15, 1.0)
	var over_sat := maxf(0.0, (_cfg_w - 7.0) * 0.25)
	var residual_n := (1.0 - sa) * 0.48
	for r in range(G):
		for c in range(G):
			var target := _clean_pixel(r, c, kind)
			var generic := _clean_pixel(r, c, 1 - kind) * 0.5 + target * 0.5
			var base := lerpf(generic, target, cond_blend)
			var val := clampf(base + residual_n * _noise_field[r * G + c], 0.0, 1.0)
			if over_sat > 0.0:
				val = clampf((val - 0.45) * (1.0 + over_sat * 2.4) + 0.45, 0.0, 1.0)
			var col := Color(val * 0.72, val * 0.90, minf(1.0, val * 1.08), 1.0)
			if val > 0.62:
				col = col.lerp(Palette.CORAL if over_sat < 0.2 else Palette.GOLD, (val - 0.62) * 2.2)
			_canvas.draw_rect(Rect2(rx + float(c) * cell, gy + float(r) * cell, cell + 0.5, cell + 0.5), col, true)
	_canvas.draw_rect(Rect2(rx, gy, g_sz, g_sz), Palette.CORAL if over_sat > 0.2 else Palette.EMERALD, false, 1.8)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, gy + g_sz + 20.0), "② 去噪预测重建 x̂_0（CFG w = %.1f）" % _cfg_w, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL if over_sat > 0.2 else Palette.EMERALD)

	# Bottom signal-to-noise bar
	var bar_y := gy + g_sz + 40.0
	var bw := sz.x - pad * 2.0 - 24.0
	_canvas.draw_rect(Rect2(pad + 12.0, bar_y, bw, 14.0), Color(0.14, 0.16, 0.24, 0.9), true)
	_canvas.draw_rect(Rect2(pad + 12.0, bar_y, bw * ab, 14.0), Palette.EMERALD, true)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(pad + 16.0, bar_y + 11.0), "保留清晰信号 ᾱ_t = %.1f%%   |   噪声能量 = %.1f%%" % [ab * 100.0, (1.0 - ab) * 100.0], HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)


func _draw_flow(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.62

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 采样路径几何对比：传统 DDPM 弯折随机曲线 vs Flow Matching 笔直速度场", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var tr := Rect2(pad, 42.0, split_x - pad * 2.0, sz.y - 64.0)
	_canvas.draw_rect(tr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(tr, Palette.PANEL_BORDER, false, 1.4)

	var x_left := tr.position.x + 62.0
	var x_right := tr.position.x + tr.size.x - 62.0
	var y_top := tr.position.y + tr.size.y * 0.30
	var y_bot := tr.position.y + tr.size.y * 0.72

	# Noise cloud on left, Data manifold on right
	_canvas.draw_circle(Vector2(x_left, tr.position.y + tr.size.y * 0.50), 34.0, Color(0.28, 0.34, 0.48, 0.45))
	_canvas.draw_arc(Vector2(x_left, tr.position.y + tr.size.y * 0.50), 34.0, 0.0, TAU, 32, Palette.TEXT_MUTED, 1.5, true)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(x_left - 24, tr.position.y + tr.size.y * 0.50 + 4), "噪声 N(0,I)", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)

	_canvas.draw_circle(Vector2(x_right, y_top), 24.0, Color(0.10, 0.32, 0.26, 0.75))
	_canvas.draw_arc(Vector2(x_right, y_top), 24.0, 0.0, TAU, 24, Palette.EMERALD, 1.8, true)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(x_right - 18, y_top + 4), "病灶图", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)

	_canvas.draw_circle(Vector2(x_right, y_bot), 24.0, Color(0.10, 0.24, 0.38, 0.75))
	_canvas.draw_arc(Vector2(x_right, y_bot), 24.0, 0.0, TAU, 24, Palette.CYAN, 1.8, true)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(x_right - 18, y_bot + 4), "正常图", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CYAN)

	# Curved noisy DDPM trajectory (coral)
	var ddpm_pts := PackedVector2Array()
	var n_vis := clampi(_nfe_steps, 4, 24)
	for s in range(n_vis + 1):
		var f := float(s) / float(n_vis)
		var x := lerpf(x_left + 32.0, x_right - 24.0, f)
		var y := lerpf(tr.position.y + tr.size.y * 0.46, y_top, f) - sin(f * PI) * 58.0 + sin(f * PI * 5.0) * 14.0 * (1.0 - f)
		ddpm_pts.append(Vector2(x, y))
	Palette.draw_glow_polyline(_canvas, ddpm_pts, Palette.CORAL, 2.2, 0.25)
	for pt in ddpm_pts:
		_canvas.draw_circle(pt, 3.0, Palette.CORAL)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(tr.position.x + tr.size.x * 0.32, y_top - 42.0), "DDPM 弯折随机路径（步少易偏航）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)

	# Straight Flow Matching ODE trajectory (emerald)
	var f_start := Vector2(x_left + 32.0, tr.position.y + tr.size.y * 0.56)
	var f_end := Vector2(x_right - 24.0, y_bot)
	Palette.draw_glow_arrow(_canvas, f_start, f_end, Palette.EMERALD, 2.6)
	for s in range(1, mini(_nfe_steps, 12)):
		var f := float(s) / float(mini(_nfe_steps, 12))
		Palette.draw_glow_dot(_canvas, f_start.lerp(f_end, f), 3.6, Palette.GOLD)
	var flow_pkt := f_start.lerp(f_end, fmod(_pulse * 0.5, 1.0))
	Palette.draw_glow_dot(_canvas, flow_pkt, 5.5, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(tr.position.x + tr.size.x * 0.28, y_bot + 32.0), "Flow Matching 笔直速度场（4~8 步直达！）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# Right panel: NFE Steps vs Generation Quality Comparison
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 采样步数 NFE vs 图像清晰度", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	var cr := Rect2(rx, 42.0, rw, sz.y - 64.0)
	_canvas.draw_rect(cr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cr, Palette.PANEL_BORDER, false, 1.4)

	var plot := Rect2(cr.position.x + 34.0, cr.position.y + 24.0, cr.size.x - 48.0, cr.size.y - 68.0)
	var d_curve := PackedVector2Array()
	var f_curve := PackedVector2Array()
	for s in range(25):
		var nf := 4 + int(round(46.0 * float(s) / 24.0))
		var fx := float(s) / 24.0
		d_curve.append(Vector2(plot.position.x + fx * plot.size.x, plot.position.y + (1.0 - (_ddpm_quality(nf) - 0.25) / 0.75) * plot.size.y))
		f_curve.append(Vector2(plot.position.x + fx * plot.size.x, plot.position.y + (1.0 - (_flow_quality(nf) - 0.25) / 0.75) * plot.size.y))
	Palette.draw_glow_polyline(_canvas, d_curve, Palette.CORAL, 2.2, 0.22)
	Palette.draw_glow_polyline(_canvas, f_curve, Palette.EMERALD, 2.5, 0.25)

	var cur_fx := clampf(float(_nfe_steps - 4) / 46.0, 0.0, 1.0)
	var cx := plot.position.x + cur_fx * plot.size.x
	_canvas.draw_line(Vector2(cx, plot.position.y), Vector2(cx, plot.position.y + plot.size.y), Palette.GOLD, 1.5, true)
	Palette.draw_glow_dot(_canvas, Vector2(cx, plot.position.y + (1.0 - (_ddpm_quality(_nfe_steps) - 0.25) / 0.75) * plot.size.y), 5.5, Palette.CORAL)
	Palette.draw_glow_dot(_canvas, Vector2(cx, plot.position.y + (1.0 - (_flow_quality(_nfe_steps) - 0.25) / 0.75) * plot.size.y), 6.0, Palette.EMERALD)

	Palette.draw_text(_canvas, Palette.font_math, Vector2(plot.position.x, plot.position.y + plot.size.y + 18), "4步          16步          32步          50步", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(plot.position.x, plot.position.y + plot.size.y + 36), "绿=Flow Matching   红=DDPM", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MAIN)
