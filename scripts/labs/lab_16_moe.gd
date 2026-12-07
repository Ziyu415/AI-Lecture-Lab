extends LabBase
## Lab 3.6: Sparse Mixture of Experts (MoE)
## Interactive clinical token routing, Top-K sparse gating, Shared Expert (DeepSeekMoE),
## and Load Balancing Loss toggle showing Expert Collapse vs healthy specialization.

const TOKENS: Array = [
	{"text": "左肺上叶", "domain": "影像定位", "col": Palette.CYAN,    "logits": [3.2, 2.1, 0.2, -0.4, 0.5, -0.2]},
	{"text": "毛刺结节", "domain": "影像征象", "col": Palette.CYAN,    "logits": [2.0, 3.4, 0.3, -0.3, 1.1, -0.5]},
	{"text": "CRP升高",  "domain": "检验指标", "col": Palette.GOLD,    "logits": [0.1, 0.4, 3.3, 0.8, 1.8, -0.3]},
	{"text": "白细胞",   "domain": "检验指标", "col": Palette.GOLD,    "logits": [-0.2, 0.2, 3.1, 0.9, 1.6, 0.0]},
	{"text": "阿莫西林", "domain": "药理治疗", "col": Palette.EMERALD, "logits": [-0.3, 0.0, 0.9, 3.5, 1.4, -0.2]},
	{"text": "每日两次", "domain": "药理治疗", "col": Palette.EMERALD, "logits": [-0.4, -0.2, 0.4, 3.2, 0.5, 1.7]},
	{"text": "鉴别诊断", "domain": "临床推理", "col": Palette.VIOLET,  "logits": [0.8, 1.2, 1.1, 0.5, 3.4, 0.9]},
	{"text": "建议随访", "domain": "临床句法", "col": Palette.CORAL,   "logits": [0.2, 0.4, -0.1, 0.6, 1.5, 3.3]},
]

const EXPERTS: Array = [
	{"id": "E1", "name": "影像定位", "col": Palette.CYAN},
	{"id": "E2", "name": "病灶征象", "col": Color(0.28, 0.72, 0.98)},
	{"id": "E3", "name": "检验生化", "col": Palette.GOLD},
	{"id": "E4", "name": "药理用药", "col": Palette.EMERALD},
	{"id": "E5", "name": "鉴别推理", "col": Palette.VIOLET},
	{"id": "E6", "name": "临床句法", "col": Palette.CORAL},
]

const N_EXPERTS := 6

var _active_tok: int = 0
var _top_k: int = 2
var _use_balance: bool = true
var _use_shared: bool = true
var _pulse: float = 0.0

var _cur_probs: PackedFloat64Array = PackedFloat64Array()
var _cur_selected: Array = []
var _expert_loads: PackedFloat64Array = PackedFloat64Array()
var _expert_mean_p: PackedFloat64Array = PackedFloat64Array()
var _aux_loss: float = 1.0
var _token_rects: Array = []

var _auto_demo := false
var _auto_timer := 0.0
var _auto_steps := 0

var _canvas: Control
var _topk_opt: OptionButton
var _bal_chk: CheckButton
var _shared_chk: CheckButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_16"


func get_lab_title() -> String:
	return "3.6 混合专家架构 MoE · 稀疏路由、共享专家与负载均衡"


func _ready() -> void:
	_build_ui()
	_recompute_routing()
	_update_formula()
	_update_status()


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
		"稀疏路由配置",
		Palette.CYAN,
		"什么是混合专家架构 MoE？",
		"用「轻量化路由器 + 多位专科专家」替代传统 Transformer 里庞大的单一稠密 FFN。",
		"[b][color=#38BDF8]一、容量与算力解耦[/color][/b]\n" +
		"稠密模型每处理一个词都要动用 100% 的参数；MoE 把 FFN 拆成 N 个专科专家，每次只激活分数最高的 Top-K 个。\n" +
		"例如 [b]DeepSeek-V3[/b] 总参数高达 671B（百科全书级医学与通识容量），但每个 Token 仅激活 37B 参数，推理速度与小模型相当。\n\n" +
		"[b][color=#34D399]二、医学基础模型的天然契合[/color][/b]\n" +
		"不同专科知识（放射影像、病理、检验、药理）由不同专家独立专精，避免参数互相挤压干扰。"
	))

	_topk_opt = Palette.make_option_button()
	_topk_opt.add_item("Top-1 极致稀疏路由", 1)
	_topk_opt.add_item("Top-2 标准双专家路由", 2)
	_topk_opt.selected = 1
	_topk_opt.item_selected.connect(func(idx: int) -> void:
		_top_k = _topk_opt.get_item_id(idx)
		_recompute_routing()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_topk_opt)

	var bal_pair: Dictionary = Palette.make_toggle_with_help(
		"负载均衡损失 L_aux",
		_use_balance,
		"负载均衡与路由塌缩",
		"关闭此项会立即看到经典的「路由塌缩」：绝大多数词涌入 1 号专家，其余专家闲置饿死。",
		"[b][color=#FB7185]为什么不加惩罚就会路由塌缩？[/color][/b]\n" +
		"训练初期某个专家只要稍微好用一点，就会拿到更多 Token → 学得更快 → 拿到更多 Token，形成马太效应。最终 85%+ 流量挤死在 1~2 个专家里，大模型的稀疏容量白白浪费。\n\n" +
		"[b][color=#34D399]辅助均衡损失 L_aux = α · N · Σ f_i · P_i[/color][/b]\n" +
		"当分配比例 f_i 与平均路由概率 P_i 高度集中在少数专家时，点积和 Σ f_i·P_i 剧烈飙升，迫使梯度把流量均匀分散给所有专家（理想均衡时 Σ=1/N，L_aux 最小）。"
	)
	_bal_chk = bal_pair["check"]
	_bal_chk.toggled.connect(func(v: bool) -> void:
		_use_balance = v
		_recompute_routing()
		_update_formula()
		_update_status()
		pulse_symbol("aux", 0.65)
		_canvas.queue_redraw()
	)
	col.add_child(bal_pair["row"])

	var sh_pair: Dictionary = Palette.make_toggle_with_help(
		"共享专家 Shared",
		_use_shared,
		"DeepSeekMoE 共享专家设计",
		"常驻 1 位「全科共享专家」处理所有词的通用语法，让路由专家更纯粹地专注细分专科。",
		"[b][color=#34D399]为什么需要共享专家？[/color][/b]\n" +
		"如果不设共享专家，E1~E6 每个专家都必须重复背诵“的、了、患者、建议”等通用语法，造成参数冗余。\n" +
		"[b]DeepSeekMoE / Qwen-MoE[/b] 划出常驻的共享专家 E_shared 接管通用常识，让 6 位路由专家腾出 100% 容量专精影像、检验、药理等垂直知识。"
	)
	_shared_chk = sh_pair["check"]
	_shared_chk.toggled.connect(func(v: bool) -> void:
		_use_shared = v
		_recompute_routing()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(sh_pair["row"])

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "下一临床词"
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
		_auto_steps = 0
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


func _softmax(logits: Array) -> PackedFloat64Array:
	var m := -1e9
	for v in logits:
		m = maxf(m, float(v))
	var res := PackedFloat64Array()
	res.resize(logits.size())
	var s := 0.0
	for i in range(logits.size()):
		res[i] = exp(float(logits[i]) - m)
		s += res[i]
	for i in range(logits.size()):
		res[i] /= maxf(s, 1e-9)
	return res


func _effective_logits(tok_idx: int) -> Array:
	var base: Array = TOKENS[tok_idx]["logits"]
	var out: Array = []
	for e in range(N_EXPERTS):
		var v: float = float(base[e])
		if not _use_balance:
			if e == 0:
				v += 4.6
			elif e == 1:
				v += 1.6
			else:
				v -= 1.8
		out.append(v)
	return out


func _select_top_k(probs: PackedFloat64Array, k: int) -> Array:
	var idxs: Array = []
	for i in range(probs.size()):
		idxs.append(i)
	idxs.sort_custom(func(a: int, b: int) -> bool: return probs[a] > probs[b])
	var sum_p := 0.0
	for j in range(k):
		sum_p += probs[int(idxs[j])]
	var chosen: Array = []
	for j in range(k):
		var idx := int(idxs[j])
		chosen.append([idx, probs[idx] / maxf(sum_p, 1e-9)])
	return chosen


func _recompute_routing() -> void:
	_expert_loads.resize(N_EXPERTS)
	_expert_mean_p.resize(N_EXPERTS)
	for e in range(N_EXPERTS):
		_expert_loads[e] = 0.0
		_expert_mean_p[e] = 0.0

	var total_slots := float(TOKENS.size() * _top_k)
	for t in range(TOKENS.size()):
		var p := _softmax(_effective_logits(t))
		var topk := _select_top_k(p, _top_k)
		for e in range(N_EXPERTS):
			_expert_mean_p[e] += p[e] / float(TOKENS.size())
		for item in topk:
			_expert_loads[int(item[0])] += 1.0 / total_slots
		if t == _active_tok:
			_cur_probs = p
			_cur_selected = topk

	var dot := 0.0
	for e in range(N_EXPERTS):
		dot += _expert_loads[e] * _expert_mean_p[e]
	_aux_loss = float(N_EXPERTS) * dot


func _process(delta: float) -> void:
	_pulse += delta * 2.8
	if _auto_demo:
		_auto_timer += delta
		if _auto_timer >= 1.05:
			_auto_timer = 0.0
			_auto_steps += 1
			step_forward()
			if _auto_steps % 8 == 0:
				_use_balance = not _use_balance
				_bal_chk.set_pressed_no_signal(_use_balance)
				_recompute_routing()
				_update_formula()
				_update_status()
	_canvas.queue_redraw()


func step_forward() -> void:
	_active_tok = (_active_tok + 1) % TOKENS.size()
	_recompute_routing()
	_update_formula()
	_update_status()
	pulse_symbol("gate", 0.55)
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_active_tok = 0
	_top_k = 2
	_topk_opt.selected = 1
	_use_balance = true
	_bal_chk.set_pressed_no_signal(true)
	_use_shared = true
	_shared_chk.set_pressed_no_signal(true)
	_recompute_routing()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _active_param_ratio() -> float:
	var total_e := float(N_EXPERTS + (1 if _use_shared else 0))
	var active_e := float(_top_k + (1 if _use_shared else 0))
	return active_e / total_e


func _update_status() -> void:
	var tok: Dictionary = TOKENS[_active_tok]
	var route_parts: Array[String] = []
	for item in _cur_selected:
		var e_idx: int = int(item[0])
		var w: float = float(item[1])
		route_parts.append("%s(%.2f)" % [EXPERTS[e_idx]["id"], w])
	var route_str := " + ".join(route_parts)
	if _use_shared:
		route_str += " + Shared"
	var state_str := "负载健康均衡" if _use_balance else "警告：发生路由塌缩！E1 严重过载"
	_status_lbl.text = "当前词：「%s」（%s）\n激活路径：%s\n单步激活参数比：%.0f%%（%d/%d 专家）\n状态：%s" % [
		tok["text"], tok["domain"], route_str,
		_active_param_ratio() * 100.0,
		_top_k + (1 if _use_shared else 0),
		N_EXPERTS + (1 if _use_shared else 0),
		state_str
	]


func _update_formula() -> void:
	var tokens: Array = [
		{"key": "y", "text": "y = Σ_{i∈TopK} ", "color": Palette.HEX_TEXT},
		{"key": "gate", "text": "G_i(x)", "color": Palette.HEX_GOLD},
		{"key": "exp", "text": "·E_i(x)", "color": Palette.HEX_CYAN},
	]
	if _use_shared:
		tokens.append({"key": "sh", "text": " + E_shared(x)", "color": Palette.HEX_EMERALD})
	tokens.append({"key": "aux", "text": ",   L_aux = α·N·Σ f_i·P_i", "color": Palette.HEX_CORAL if not _use_balance else Palette.HEX_VIOLET})

	var active_pct := _active_param_ratio() * 100.0
	var sub := "K = %d/%d  |  Active Params = %.0f%%  |  L_aux = %.2f (ideal=1.00)  |  Balance = %s" % [
		_top_k, N_EXPERTS, active_pct, _aux_loss, "ON" if _use_balance else "OFF"
	]
	var detail := "[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n" + \
		"• [color=#FBBF24][b]G_i(x)[/b][/color]：门控路由器经 Softmax 后仅保留前 K 名并重新归一化的权重。\n" + \
		"• [b]E_i(x)[/b]：第 i 位专科专家 FFN，未入选的专家完全跳过计算（0 FLOPs）。\n" + \
		"• [color=#34D399][b]E_shared(x)[/b][/color]：共享专家，无论路由结果如何均常驻参与，吸收通用语法与基础逻辑。\n" + \
		"• [color=#FB7185][b]L_aux[/b][/color]：辅助均衡损失，f_i 为实际落入专家 i 的 Token 占比，P_i 为路由器给专家 i 的平均概率；完美均衡时 N·Σ f_i·P_i = 1.00，塌缩时暴涨至 3~5。"
	emit_formula("MoE · 稀疏门控与负载均衡", tokens, sub, "", "Top-K 稀疏路由实现参数容量与单步算力解耦，L_aux 防止路由塌缩。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		var pos: Vector2 = event.position
		for i in range(_token_rects.size()):
			var r: Rect2 = _token_rects[i]
			if r.has_point(pos):
				_active_tok = i
				_recompute_routing()
				_update_formula()
				_update_status()
				_canvas.queue_redraw()
				return
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return

	var pad := 16.0
	var split_x := sz.x * 0.65

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 稀疏动态路由（点击任意临床词查看专家分配）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var left_w := split_x - pad * 2.0
	var tok_w := minf((left_w - 7.0 * 6.0) / 8.0, 68.0)
	var tok_gap := (left_w - tok_w * 8.0) / 7.0
	var tok_y := 42.0

	_token_rects.clear()
	var active_tok_bot := Vector2.ZERO
	for i in range(TOKENS.size()):
		var tk: Dictionary = TOKENS[i]
		var tx := pad + float(i) * (tok_w + tok_gap)
		var r := Rect2(tx, tok_y, tok_w, 36.0)
		_token_rects.append(r)
		var is_cur := (i == _active_tok)
		var tcol: Color = tk["col"]
		_canvas.draw_rect(r, Color(tcol.r * 0.30, tcol.g * 0.30, tcol.b * 0.30, 0.96) if is_cur else Color(0.08, 0.12, 0.20, 0.90), true)
		_canvas.draw_rect(r, tcol if is_cur else Palette.PANEL_BORDER, false, 2.0 if is_cur else 1.0)
		Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(4, 22), str(tk["text"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if is_cur else Palette.TEXT_MUTED)
		if is_cur:
			active_tok_bot = Vector2(tx + tok_w * 0.5, tok_y + 36.0)

	var router_w := 220.0
	var router_h := 46.0
	var router_cx := pad + left_w * (0.43 if _use_shared else 0.50)
	var router_y := sz.y * 0.36
	var router_r := Rect2(router_cx - router_w * 0.5, router_y, router_w, router_h)

	var r_top := Vector2(router_cx, router_y)
	var tk_col: Color = TOKENS[_active_tok]["col"]
	Palette.draw_glow_line(_canvas, active_tok_bot, r_top, tk_col, 2.4)
	var pkt := active_tok_bot.lerp(r_top, fmod(_pulse * 0.65, 1.0))
	Palette.draw_glow_dot(_canvas, pkt, 4.8, tk_col)

	_canvas.draw_rect(router_r, Color(0.16, 0.14, 0.28, 0.96), true)
	_canvas.draw_rect(router_r, Palette.GOLD, false, 2.0)
	Palette.draw_text(_canvas, Palette.font_bold, router_r.position + Vector2(18, 20), "门控路由器 Router Gate", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, router_r.position + Vector2(22, 38), "G(x) = Top-%d(Softmax(x·W_g))" % _top_k, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MAIN)

	var exp_y := sz.y * 0.68
	var exp_h := 68.0
	var exp_zone_w := left_w * (0.81 if _use_shared else 1.0)
	var exp_w := minf((exp_zone_w - 5.0 * 8.0) / float(N_EXPERTS), 82.0)
	var exp_gap := (exp_zone_w - exp_w * float(N_EXPERTS)) / 5.0
	var r_bot := Vector2(router_cx, router_y + router_h)

	var sel_map: Dictionary = {}
	for item in _cur_selected:
		sel_map[int(item[0])] = float(item[1])

	for e in range(N_EXPERTS):
		var ex: Dictionary = EXPERTS[e]
		var x0 := pad + float(e) * (exp_w + exp_gap)
		var er := Rect2(x0, exp_y, exp_w, exp_h)
		var e_top := Vector2(x0 + exp_w * 0.5, exp_y)
		var is_sel := sel_map.has(e)
		var ecol: Color = ex["col"]
		var load_pct := _expert_loads[e] * 100.0
		var collapsed := (not _use_balance) and load_pct > 45.0

		if is_sel:
			var w_val: float = float(sel_map[e])
			var line_col := Palette.CORAL if collapsed else ecol
			Palette.draw_glow_line(_canvas, r_bot, e_top, line_col, 1.8 + w_val * 3.2)
			var mid := r_bot.lerp(e_top, 0.56)
			Palette.draw_text(_canvas, Palette.font_math, mid + Vector2(-14, -4), "%.2f" % w_val, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
			var bp := r_bot.lerp(e_top, fmod(_pulse * 0.65 + float(e) * 0.15, 1.0))
			Palette.draw_glow_dot(_canvas, bp, 4.5, line_col)
		else:
			_canvas.draw_line(r_bot, e_top, Color(0.30, 0.35, 0.45, 0.20), 1.0, true)

		var fill := Color(ecol.r * 0.28, ecol.g * 0.28, ecol.b * 0.28, 0.96) if is_sel else Color(0.07, 0.10, 0.17, 0.78)
		if collapsed:
			fill = Color(0.42, 0.10, 0.16, 0.96)
		_canvas.draw_rect(er, fill, true)
		_canvas.draw_rect(er, Palette.CORAL if collapsed else (ecol if is_sel else Palette.PANEL_BORDER), false, 2.2 if (is_sel or collapsed) else 1.0)
		Palette.draw_text(_canvas, Palette.font_bold, er.position + Vector2(6, 20), str(ex["id"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE if is_sel else Palette.TEXT_MUTED)
		Palette.draw_text(_canvas, Palette.font_ui, er.position + Vector2(6, 38), str(ex["name"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if is_sel else Palette.TEXT_DIM)
		var state_txt := "激活" if is_sel else "休眠"
		Palette.draw_text(_canvas, Palette.font_math, er.position + Vector2(6, 56), "%s %.0f%%" % [state_txt, load_pct], HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL if collapsed else (Palette.EMERALD if is_sel else Palette.TEXT_DIM))

	if _use_shared:
		var sx := pad + exp_zone_w + 14.0
		var sw := maxf(76.0, left_w - exp_zone_w - 14.0)
		var sr := Rect2(sx, exp_y, sw, exp_h)
		var s_top := Vector2(sx + sw * 0.5, exp_y)
		Palette.draw_glow_line(_canvas, active_tok_bot, s_top, Palette.EMERALD, 2.0)
		var spkt := active_tok_bot.lerp(s_top, fmod(_pulse * 0.55 + 0.3, 1.0))
		Palette.draw_glow_dot(_canvas, spkt, 4.2, Palette.EMERALD)

		_canvas.draw_rect(sr, Color(0.08, 0.30, 0.22, 0.96), true)
		_canvas.draw_rect(sr, Palette.EMERALD, false, 2.0)
		Palette.draw_text(_canvas, Palette.font_bold, sr.position + Vector2(6, 20), "Shared", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)
		Palette.draw_text(_canvas, Palette.font_ui, sr.position + Vector2(6, 38), "全科共享", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)
		Palette.draw_text(_canvas, Palette.font_math, sr.position + Vector2(6, 56), "常驻 100%", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)

	var cap_y := exp_y + exp_h + 26.0
	if _use_balance:
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(pad, cap_y), "不同临床词各归其位：每次仅点亮 Top-%d 位专科专家，其余休眠省算力。" % _top_k, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)
	else:
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, cap_y), "⚠ 未加负载均衡：路由塌缩至 E1/E2，E3~E6 专家被饿死闲置！", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)

	# --- Divider ---
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# --- Right Panel: Expert Utilization Histogram + Capacity vs FLOPs Gauge ---
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 专家负载监控（检测路由塌缩）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD if _use_balance else Palette.CORAL)

	var hist_r := Rect2(rx, 38.0, rw, sz.y * 0.46)
	_canvas.draw_rect(hist_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(hist_r, Palette.PANEL_BORDER if _use_balance else Palette.CORAL, false, 1.5)

	var bar_area_y := hist_r.position.y + 24.0
	var bar_area_h := hist_r.size.y - 54.0
	var bw := (hist_r.size.x - 24.0) / float(N_EXPERTS)

	var ideal_frac := 1.0 / float(N_EXPERTS)
	var ideal_y := bar_area_y + bar_area_h * (1.0 - ideal_frac / 0.85)
	_canvas.draw_line(Vector2(hist_r.position.x + 8, ideal_y), Vector2(hist_r.position.x + hist_r.size.x - 8, ideal_y), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.55), 1.4, true)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(hist_r.position.x + hist_r.size.x - 76, ideal_y - 4), "均衡 16.7%", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	for e in range(N_EXPERTS):
		var load_v := _expert_loads[e]
		var bh := clampf(load_v / 0.85, 0.02, 1.0) * bar_area_h
		var bx := hist_r.position.x + 14.0 + float(e) * bw
		var by := bar_area_y + bar_area_h - bh
		var bcol: Color = Palette.CORAL if load_v > 0.40 else (Palette.TEXT_DIM if load_v < 0.03 else EXPERTS[e]["col"])
		_canvas.draw_rect(Rect2(bx, by, bw - 8.0, bh), bcol, true)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(bx, by - 4), "%.0f%%" % (load_v * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(bx + 2, bar_area_y + bar_area_h + 16), str(EXPERTS[e]["id"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	var g_y := hist_r.position.y + hist_r.size.y + 16.0
	var g_r := Rect2(rx, g_y, rw, sz.y - g_y - 14.0)
	_canvas.draw_rect(g_r, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(g_r, Palette.PANEL_BORDER, false, 1.4)
	Palette.draw_text(_canvas, Palette.font_bold, g_r.position + Vector2(10, 22), "③ 容量 vs 单步算力解耦", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)

	var total_e := N_EXPERTS + (1 if _use_shared else 0)
	var active_e := _top_k + (1 if _use_shared else 0)
	var max_bar := g_r.size.x - 24.0

	Palette.draw_text(_canvas, Palette.font_ui, g_r.position + Vector2(12, 44), "总参数容量（知识库规模）：%d× 专家" % total_e, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	_canvas.draw_rect(Rect2(g_r.position.x + 12, g_r.position.y + 50, max_bar, 15.0), Palette.CYAN, true)

	var act_w := max_bar * _active_param_ratio()
	Palette.draw_text(_canvas, Palette.font_ui, g_r.position + Vector2(12, 84), "单 Token 实际算力：%d/%d（仅 %.0f%%）" % [active_e, total_e, _active_param_ratio() * 100.0], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
	_canvas.draw_rect(Rect2(g_r.position.x + 12, g_r.position.y + 90, max_bar, 15.0), Color(0.12, 0.16, 0.24, 0.9), true)
	_canvas.draw_rect(Rect2(g_r.position.x + 12, g_r.position.y + 90, act_w, 15.0), Palette.EMERALD, true)

	var loss_col := Palette.EMERALD if _aux_loss < 1.3 else Palette.CORAL
	Palette.draw_text(_canvas, Palette.font_math, g_r.position + Vector2(12, 124), "L_aux = %.2f  (理想均衡 = 1.00)" % _aux_loss, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, loss_col)
