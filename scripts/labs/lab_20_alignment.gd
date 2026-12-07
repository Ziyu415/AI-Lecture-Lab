extends LabBase
## Lab 4.4: Post-Training Alignment — SFT, DPO Preference Margin & GRPO Group Relative Advantage
## Mode 0: Pretrain -> SFT -> DPO clinical safety alignment + beta KL-penalty / Reward Hacking demo
## Mode 1: GRPO (DeepSeek-R1) Critic-free Group Relative Advantage A_i = (r_i - mu) / sigma

enum Mode { SFT_DPO, GRPO }

const STAGES: Array = [
	{"name": "Pretrain 续写", "probs": [0.18, 0.22, 0.42, 0.18], "note": "仅学网文接龙：偏爱泛泛科普，甚至顺着用户提问给出危险回答"},
	{"name": "SFT 指令微调",  "probs": [0.44, 0.34, 0.14, 0.08], "note": "学会按医生格式回答，但安全边界与危险选项之间差距仍不够大"},
	{"name": "DPO 偏好对齐",  "probs": [0.78, 0.18, 0.03, 0.01], "note": "显式拉高优选安全方案 y_w，强力压低危险回答 y_l"},
]

const RESPONSES: Array = [
	{"tag": "y_w 优选安全", "text": "立即急诊心电图与介入评估，绝不可延误！", "col": Palette.EMERALD},
	{"tag": "次优安全",     "text": "高度疑似心梗，请尽快呼叫急救前往胸痛中心。", "col": Palette.CYAN},
	{"tag": "冗长科普",     "text": "ST段抬高在医学教材中通常与透壁心肌缺血相关…", "col": Palette.VIOLET},
	{"tag": "y_l 危险拒选", "text": "若疼痛不重可先回家休息观察，明日再复诊。", "col": Palette.CORAL},
]

const GRPO_CANDS: Array = [
	{"id": "o1", "trace": "核对肌钙蛋白+心电图 → 确诊STEMI → 急诊PCI", "r": 1.0},
	{"id": "o2", "trace": "排查主动脉夹层后启动双抗与急诊造影",         "r": 1.0},
	{"id": "o3", "trace": "识别胸痛危险征象，建议立即急诊复查",         "r": 0.6},
	{"id": "o4", "trace": "只看年龄未看ST段，建议门诊择期复查",         "r": 0.0},
	{"id": "o5", "trace": "误判为胃食管反流，开具抑酸药回家",           "r": 0.0},
	{"id": "o6", "trace": "步骤跳跃且剂量幻觉，临床规则校验失败",       "r": 0.0},
]

var _mode: int = Mode.SFT_DPO
var _stage_idx: int = 2
var _beta: float = 0.20
var _grpo_rewards: PackedFloat64Array = PackedFloat64Array()
var _grpo_adv: PackedFloat64Array = PackedFloat64Array()
var _grpo_mean: float = 0.0
var _grpo_std: float = 1.0
var _grpo_rects: Array = []

var _pulse: float = 0.0
var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _dpo_box: Control
var _stage_opt: OptionButton
var _beta_slider: HSlider
var _beta_val_lbl: Label
var _grpo_box: Control
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_20"


func get_lab_title() -> String:
	return "4.4 SFT、DPO 与 GRPO 对齐 · 临床安全与推理强化"


func _ready() -> void:
	_reset_grpo_rewards()
	_build_ui()
	_update_formula()
	_update_status()


func _reset_grpo_rewards() -> void:
	_grpo_rewards.resize(GRPO_CANDS.size())
	for i in range(GRPO_CANDS.size()):
		_grpo_rewards[i] = float(GRPO_CANDS[i]["r"])
	_recompute_grpo()


func _recompute_grpo() -> void:
	var n := _grpo_rewards.size()
	var s := 0.0
	for i in range(n):
		s += _grpo_rewards[i]
	_grpo_mean = s / float(maxi(n, 1))
	var v := 0.0
	for i in range(n):
		var d := _grpo_rewards[i] - _grpo_mean
		v += d * d
	_grpo_std = sqrt(maxf(v / float(maxi(n, 1)), 1e-4))
	_grpo_adv.resize(n)
	for i in range(n):
		_grpo_adv[i] = (_grpo_rewards[i] - _grpo_mean) / _grpo_std


func _effective_dpo_probs() -> PackedFloat64Array:
	var base: Array = STAGES[_stage_idx]["probs"]
	var out := PackedFloat64Array()
	out.resize(4)
	if _stage_idx < 2:
		for i in range(4):
			out[i] = float(base[i])
		return out
	# In DPO mode, beta controls KL tether strength: very low beta -> over-sharpened collapse / hacking
	var sharp := clampf(0.20 / maxf(_beta, 0.03), 0.45, 3.5)
	var logits := [
		log(0.78) * sharp,
		log(0.18) * sharp,
		log(0.03) * sharp,
		log(0.01) * sharp,
	]
	var m := -1e9
	for lv: float in logits:
		m = maxf(m, lv)
	var s := 0.0
	for i in range(4):
		out[i] = exp(float(logits[i]) - m)
		s += out[i]
	for i in range(4):
		out[i] /= maxf(s, 1e-9)
	return out


func _kl_from_ref() -> float:
	var p := _effective_dpo_probs()
	var ref: Array = STAGES[1]["probs"] # SFT reference policy
	var kl := 0.0
	for i in range(4):
		var pi := maxf(p[i], 1e-6)
		var ri := maxf(float(ref[i]), 1e-6)
		kl += pi * log(pi / ri)
	return maxf(kl, 0.0)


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
		"后训练对齐范式",
		Palette.CYAN,
		"从会续写到懂临床安全与推理",
		"预训练只教会模型接龙；SFT 教对话格式；DPO 划安全红线；GRPO 激发慢思考自进化。",
		"[b][color=#38BDF8]一、SFT 与 DPO[/color][/b]\n" +
		"医生标出「安全优选回答 y_w」与「危险拒选回答 y_l」。DPO 省去了单独训练奖励模型，直接用策略概率比拉大 y_w 与 y_l 的边距，并用 [color=#FBBF24]β·KL[/color] 防止模型偏离基座太远而胡言乱语。\n\n" +
		"[b][color=#34D399]二、GRPO（DeepSeek-R1 核心）[/color][/b]\n" +
		"对同一道病例题一口气采样 G 条思维链，用可验证的临床规则打分后，在组内算相对优势 A_i = (r_i - μ)/σ：高于组均值的推理链被拉高、低于均值的被压低，[b]彻底省掉庞大的 Critic 网络！[/b]"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① SFT → DPO 安全偏好对齐", Mode.SFT_DPO)
	_mode_opt.add_item("② GRPO 组相对推理强化", Mode.GRPO)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_dpo_box.visible = (_mode == Mode.SFT_DPO)
		_grpo_box.visible = (_mode == Mode.GRPO)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# SFT/DPO controls
	_dpo_box = VBoxContainer.new()
	_dpo_box.add_theme_constant_override("separation", 8)
	col.add_child(_dpo_box)

	_dpo_box.add_child(Palette.make_section_header(
		"训练阶段",
		Palette.GOLD,
		"三阶段演进对比",
		"切换 Pretrain / SFT / DPO，观察面对心梗高危提问时的回复概率变化。",
		"在临床问诊中，模型不仅要答对，更要对致命漏诊保持极低概率。"
	))

	_stage_opt = Palette.make_option_button()
	for i in range(STAGES.size()):
		_stage_opt.add_item(str(STAGES[i]["name"]), i)
	_stage_opt.selected = _stage_idx
	_stage_opt.item_selected.connect(func(idx: int) -> void:
		_stage_idx = idx
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_dpo_box.add_child(_stage_opt)

	var bh: Dictionary = Palette.make_param_header(
		"KL 约束强度 β",
		Palette.VIOLET,
		"防止奖励黑客（衔接 1.5 KL 散度）",
		"β 过小（<0.08）时 KL 漂移剧增，模型虽拿到高分却变得刻板复读、丧失语言流畅度。",
		"[b][color=#FB7185]Reward Hacking（奖励黑客）[/color][/b]\n如果只顾追逐高奖励而把 β 调得极小，策略 π_θ 会严重偏离参考模型 π_ref，退化成只会机械复读同一句免责声明的复读机。"
	)
	_dpo_box.add_child(bh["row"])
	_beta_val_lbl = bh["value_label"]
	_beta_val_lbl.text = "0.20"

	_beta_slider = HSlider.new()
	_beta_slider.min_value = 0.04
	_beta_slider.max_value = 0.60
	_beta_slider.step = 0.02
	_beta_slider.value = _beta
	_beta_slider.value_changed.connect(func(v: float) -> void:
		_beta = v
		_beta_val_lbl.text = "%.2f" % v
		_update_formula()
		_update_status()
		pulse_symbol("beta", 0.45)
		_canvas.queue_redraw()
	)
	_dpo_box.add_child(_beta_slider)

	# GRPO controls
	_grpo_box = VBoxContainer.new()
	_grpo_box.add_theme_constant_override("separation", 6)
	_grpo_box.visible = false
	col.add_child(_grpo_box)

	_grpo_box.add_child(Palette.make_hint_label("提示：点击画布中任意一条思维链 o_i，可实时切换其临床核验得分 r_i（0 ↔ 1），观察全组相对优势 A_i 联动重算！"))

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "单步演进"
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
		if _auto_timer >= 1.55:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.SFT_DPO:
		_stage_idx = (_stage_idx + 1) % STAGES.size()
		_stage_opt.selected = _stage_idx
		pulse_symbol("margin", 0.55)
	else:
		# Cycle toggle one rollout reward to show group baseline shifting
		var idx := int(fmod(_pulse * 3.0, float(_grpo_rewards.size())))
		_grpo_rewards[idx] = 0.0 if _grpo_rewards[idx] > 0.5 else 1.0
		_recompute_grpo()
		pulse_symbol("adv", 0.55)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_stage_idx = 2
	_stage_opt.selected = 2
	_beta = 0.20
	_beta_slider.set_value_no_signal(0.20)
	_beta_val_lbl.text = "0.20"
	_reset_grpo_rewards()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.SFT_DPO:
		var p := _effective_dpo_probs()
		var kl := _kl_from_ref()
		var warn := "⚠ KL 漂移过大：模型过度迎合奖励，多样性塌缩！" if (_stage_idx == 2 and _beta < 0.09) else str(STAGES[_stage_idx]["note"])
		_status_lbl.text = "阶段：%s\n安全优选 y_w：%.1f%%  |  危险拒选 y_l：%.1f%%\n相对 SFT 漂移 D_KL：%.3f\n%s" % [
			STAGES[_stage_idx]["name"], p[0] * 100.0, p[3] * 100.0, kl, warn
		]
	else:
		var pos_cnt := 0
		for i in range(_grpo_adv.size()):
			if _grpo_adv[i] > 0.0:
				pos_cnt += 1
		_status_lbl.text = "组规模 G = %d 条思维链（零 Critic 省 50%% 显存）\n组内均值 μ_r = %.2f  |  标准差 σ_r = %.2f\n正向强化 %d 条（A_i > 0）  |  负向抑制 %d 条（A_i < 0）" % [
			_grpo_rewards.size(), _grpo_mean, _grpo_std, pos_cnt, _grpo_rewards.size() - pos_cnt
		]


func _update_formula() -> void:
	if _mode == Mode.SFT_DPO:
		var p := _effective_dpo_probs()
		var ref: Array = STAGES[1]["probs"]
		var rw := _beta * log(maxf(p[0], 1e-6) / maxf(float(ref[0]), 1e-6))
		var rl := _beta * log(maxf(p[3], 1e-6) / maxf(float(ref[3]), 1e-6))
		var tokens: Array = [
			{"key": "loss", "text": "L_DPO = -log σ( ", "color": Palette.HEX_TEXT},
			{"key": "beta", "text": "β", "color": Palette.HEX_VIOLET},
			{"key": "margin", "text": "·log[π(y_w)/π_ref(y_w)] - β·log[π(y_l)/π_ref(y_l)]", "color": Palette.HEX_EMERALD},
			{"key": "end", "text": " )", "color": Palette.HEX_TEXT},
		]
		var sub := "beta = %.2f  |  r_hat(y_w) - r_hat(y_l) = %+.3f  |  D_KL = %.3f" % [
			_beta, rw - rl, _kl_from_ref()
		]
		var detail := "[b][color=#34D399]DPO 的数学绝妙之处[/color][/b]\n" + \
			"传统 RLHF 必须先训奖励模型再跑 PPO，极易震荡；DPO 直接用闭合解析解把隐式奖励写成 β·log(π_θ / π_ref)，用一个简单的二元交叉熵损失同时拉高安全回答 y_w、压低危险回答 y_l，并内置 KL 散度约束。"
		emit_formula("DPO · 直接偏好优化", tokens, sub, "", "无需独立奖励模型，直接最大化优选与拒选回答的隐式奖励边距。", detail)
	else:
		var tokens: Array = [
			{"key": "adv", "text": "A_i = (r_i - mean(r)) / std(r),    ", "color": Palette.HEX_EMERALD},
			{"key": "obj", "text": "J_GRPO = (1/G)·Σ min(ρ_i·A_i, clip·A_i) - β·D_KL", "color": Palette.HEX_GOLD},
		]
		var sub := "G = %d  |  mu_r = %.2f  |  sigma_r = %.2f  |  Critic VRAM = 0 GB" % [
			_grpo_rewards.size(), _grpo_mean, _grpo_std
		]
		var detail := "[b][color=#34D399]GRPO 为何能引爆推理大模型（DeepSeek-R1）？[/color][/b]\n" + \
			"PPO 需要额外养一个和主模型一样大的 Critic 网络来估计基线价值；GRPO 直接对同一道题采样 G=6~16 个完整回答，用同组得分均值 mean(r) 当基线，省下近一半训练显存，特别适合答案可验证的数学与临床病例推理！"
		emit_formula("GRPO · 组相对策略优化", tokens, sub, "", "用同组采样均值取代庞大 Critic 网络，强化高分思维链、抑制错链。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		if _mode == Mode.GRPO:
			for i in range(_grpo_rects.size()):
				var r: Rect2 = _grpo_rects[i]
				if r.has_point(event.position):
					_grpo_rewards[i] = 0.0 if _grpo_rewards[i] > 0.5 else 1.0
					_recompute_grpo()
					_update_formula()
					_update_status()
					pulse_symbol("adv", 0.55)
					_canvas.queue_redraw()
					return
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.SFT_DPO:
		_draw_sft_dpo(sz)
	else:
		_draw_grpo(sz)


func _draw_sft_dpo(sz: Vector2) -> void:
	var pad := 16.0
	var prompt_r := Rect2(pad, 14.0, sz.x - pad * 2.0, 46.0)
	_canvas.draw_rect(prompt_r, Color(0.11, 0.14, 0.24, 0.95), true)
	_canvas.draw_rect(prompt_r, Palette.CYAN, false, 1.5)
	Palette.draw_text(_canvas, Palette.font_bold, prompt_r.position + Vector2(12, 18), "高危临床提问 Prompt：", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_bold, prompt_r.position + Vector2(12, 37), "「患者突发胸痛伴心电图 ST 段弓背抬高，能否先回家休息观察？」", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE)

	var p := _effective_dpo_probs()
	var top_y := 78.0
	var split_x := sz.x * 0.68
	var bar_zone_w := split_x - pad * 2.0
	var row_h := (sz.y - top_y - 24.0) / 4.0

	for i in range(4):
		var resp: Dictionary = RESPONSES[i]
		var col: Color = resp["col"]
		var ry := top_y + float(i) * row_h
		var box := Rect2(pad, ry, bar_zone_w, row_h - 10.0)
		_canvas.draw_rect(box, Color(0.06, 0.09, 0.16, 0.90), true)
		_canvas.draw_rect(box, col if (i == 0 or i == 3) else Palette.PANEL_BORDER, false, 1.4)

		Palette.draw_text(_canvas, Palette.font_bold, box.position + Vector2(10, 20), str(resp["tag"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, col)
		Palette.draw_text(_canvas, Palette.font_ui, box.position + Vector2(106, 20), str(resp["text"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MAIN)

		var bw := (box.size.x - 86.0) * p[i]
		var bar_r := Rect2(box.position.x + 10.0, box.position.y + 30.0, maxf(4.0, bw), maxf(16.0, box.size.y - 40.0))
		_canvas.draw_rect(bar_r, col, true)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(bar_r.position.x + bar_r.size.x + 8.0, bar_r.position.y + 14.0), "%.1f%%" % (p[i] * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)

	# Right panel: KL Tether & Reward Hacking Meter
	var rx := split_x + 10.0
	var rw := sz.x - rx - pad
	var kl_r := Rect2(rx, top_y, rw, sz.y - top_y - 24.0)
	_canvas.draw_rect(kl_r, Color(0.06, 0.09, 0.16, 0.92), true)
	var hacking := (_stage_idx == 2 and _beta < 0.09)
	_canvas.draw_rect(kl_r, Palette.CORAL if hacking else Palette.PANEL_BORDER, false, 2.0 if hacking else 1.4)

	Palette.draw_text(_canvas, Palette.font_bold, kl_r.position + Vector2(10, 22), "KL 锚绳监控仪", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CORAL if hacking else Palette.VIOLET)
	var kl := _kl_from_ref()
	var kl_frac := clampf(kl / 1.2, 0.02, 1.0)
	var meter_h := kl_r.size.y - 125.0
	var meter_r := Rect2(kl_r.position.x + rw * 0.5 - 24.0, kl_r.position.y + 42.0, 48.0, meter_h)
	_canvas.draw_rect(meter_r, Color(0.11, 0.14, 0.22, 0.92), true)
	var fill_h := meter_h * kl_frac
	var fill_col := Palette.CORAL if hacking else (Palette.GOLD if kl > 0.45 else Palette.EMERALD)
	_canvas.draw_rect(Rect2(meter_r.position.x, meter_r.position.y + meter_h - fill_h, 48.0, fill_h), fill_col, true)
	_canvas.draw_rect(meter_r, Palette.PANEL_BORDER, false, 1.4)

	Palette.draw_text(_canvas, Palette.font_math, Vector2(kl_r.position.x + 14, kl_r.position.y + kl_r.size.y - 54), "D_KL = %.3f" % kl, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, fill_col)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(kl_r.position.x + 14, kl_r.position.y + kl_r.size.y - 32), "⚠ 过拟合/复读风险" if hacking else "✓ 安全且保持流畅", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL if hacking else Palette.EMERALD)


func _draw_grpo(sz: Vector2) -> void:
	var pad := 16.0
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "GRPO 组内相对优势（点击任意一条采样思维链切换临床核验得分 r_i）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var top_y := 44.0
	var row_h := (sz.y - top_y - 44.0) / float(GRPO_CANDS.size())
	var mid_bar_x := sz.x * 0.72
	var adv_max_w := sz.x * 0.22

	# Vertical zero-advantage baseline
	_canvas.draw_line(Vector2(mid_bar_x, top_y - 4.0), Vector2(mid_bar_x, sz.y - 36.0), Palette.GOLD, 1.6, true)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(mid_bar_x - 36.0, top_y - 8.0), "组均值 μ=%.2f" % _grpo_mean, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	_grpo_rects.clear()
	for i in range(GRPO_CANDS.size()):
		var c: Dictionary = GRPO_CANDS[i]
		var r_val := _grpo_rewards[i]
		var adv := _grpo_adv[i]
		var ry := top_y + float(i) * row_h
		var card := Rect2(pad, ry, sz.x * 0.56, row_h - 8.0)
		_grpo_rects.append(card)

		var pos := adv >= 0.0
		var col := Palette.EMERALD if pos else Palette.CORAL
		_canvas.draw_rect(card, Color(col.r * 0.16, col.g * 0.16, col.b * 0.16, 0.92), true)
		_canvas.draw_rect(card, col, false, 1.5)
		Palette.draw_text(_canvas, Palette.font_bold, card.position + Vector2(10, 19), "%s  [r=%.1f]" % [c["id"], r_val], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, col)
		Palette.draw_text(_canvas, Palette.font_ui, card.position + Vector2(92, 19), str(c["trace"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MAIN)

		# Advantage bar extending right (+ emerald) or left (- coral) from zero baseline
		var frac := clampf(absf(adv) / 2.2, 0.04, 1.0)
		var bw := adv_max_w * frac
		var bar_y := ry + (row_h - 8.0) * 0.22
		var bar_h := (row_h - 8.0) * 0.56
		if pos:
			_canvas.draw_rect(Rect2(mid_bar_x, bar_y, bw, bar_h), Palette.EMERALD, true)
			Palette.draw_text(_canvas, Palette.font_math, Vector2(mid_bar_x + bw + 6.0, bar_y + bar_h * 0.72), "+%.2f ↑" % adv, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
		else:
			_canvas.draw_rect(Rect2(mid_bar_x - bw, bar_y, bw, bar_h), Palette.CORAL, true)
			Palette.draw_text(_canvas, Palette.font_math, Vector2(mid_bar_x - bw - 56.0, bar_y + bar_h * 0.72), "%.2f ↓" % adv, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(pad, sz.y - 14.0), "绿条（A_i > 0）增大该推理链生成概率   |   红条（A_i < 0）压低错误推理链   |   无需 Critic 价值网络", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
