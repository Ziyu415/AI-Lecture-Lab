extends CanvasLayer
## Global teaching tooltip & modal explanation system.
## Hovering any '?' badge shows a crisp viewport-clamped preview card;
## clicking opens a full structured teaching card (intuition, math, try-it guide).

var _hover_card: PanelContainer
var _hover_title: Label
var _hover_body: RichTextLabel
var _hover_foot: Label

var _modal_bg: ColorRect
var _modal_card: PanelContainer
var _modal_title: Label
var _modal_body: RichTextLabel
var _modal_close_btn: Button

var _hover_active: bool = false


func _ready() -> void:
	layer = 100
	_build_hover_card()
	_build_modal_card()
	I18n.language_changed.connect(_on_lang_changed)
	_on_lang_changed(I18n.lang)


func _on_lang_changed(_lang: String) -> void:
	if _hover_foot != null:
		_hover_foot.text = I18n.t("点击「?」展开完整教学讲解", "Click \"?\" to expand full explanation")
	if _modal_close_btn != null:
		_modal_close_btn.text = I18n.t("关闭 (Esc)", "Close (Esc)")


func _build_hover_card() -> void:
	_hover_card = PanelContainer.new()
	_hover_card.visible = false
	_hover_card.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hover_card.custom_minimum_size = Vector2(300, 0)
	_hover_card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.055, 0.080, 0.140, 0.97),
		Palette.CYAN,
		10,
		1
	))
	add_child(_hover_card)

	var vb := VBoxContainer.new()
	vb.mouse_filter = Control.MOUSE_FILTER_IGNORE
	vb.add_theme_constant_override("separation", 5)
	_hover_card.add_child(vb)

	_hover_title = Label.new()
	_hover_title.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hover_title.add_theme_font_override("font", Palette.font_bold)
	_hover_title.add_theme_font_size_override("font_size", 14)
	_hover_title.add_theme_color_override("font_color", Palette.CYAN)
	vb.add_child(_hover_title)

	_hover_body = RichTextLabel.new()
	_hover_body.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hover_body.bbcode_enabled = true
	_hover_body.fit_content = true
	_hover_body.scroll_active = false
	_hover_body.custom_minimum_size = Vector2(310, 0)
	_hover_body.add_theme_font_override("normal_font", Palette.font_ui)
	_hover_body.add_theme_font_override("bold_font", Palette.font_bold)
	_hover_body.add_theme_font_size_override("normal_font_size", 13)
	_hover_body.add_theme_font_size_override("bold_font_size", 13)
	vb.add_child(_hover_body)

	_hover_foot = Label.new()
	_hover_foot.text = "点击「?」展开完整教学讲解"
	_hover_foot.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hover_foot.add_theme_font_size_override("font_size", 11)
	_hover_foot.add_theme_color_override("font_color", Palette.GOLD)
	vb.add_child(_hover_foot)


func _build_modal_card() -> void:
	_modal_bg = ColorRect.new()
	_modal_bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	_modal_bg.color = Color(0.02, 0.03, 0.06, 0.72)
	_modal_bg.visible = false
	_modal_bg.mouse_filter = Control.MOUSE_FILTER_STOP
	_modal_bg.gui_input.connect(func(ev: InputEvent) -> void:
		if ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed:
			hide_modal()
	)
	add_child(_modal_bg)

	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	center.mouse_filter = Control.MOUSE_FILTER_PASS
	_modal_bg.add_child(center)

	_modal_card = PanelContainer.new()
	_modal_card.custom_minimum_size = Vector2(620, 0)
	_modal_card.mouse_filter = Control.MOUSE_FILTER_STOP
	_modal_card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.062, 0.088, 0.150, 0.99),
		Palette.CYAN,
		14,
		2
	))
	center.add_child(_modal_card)

	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 12)
	_modal_card.add_child(vb)

	var hdr := HBoxContainer.new()
	vb.add_child(hdr)

	_modal_title = Label.new()
	_modal_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_modal_title.add_theme_font_override("font", Palette.font_bold)
	_modal_title.add_theme_font_size_override("font_size", 19)
	_modal_title.add_theme_color_override("font_color", Palette.CYAN)
	hdr.add_child(_modal_title)

	_modal_close_btn = Button.new()
	_modal_close_btn.text = "关闭 (Esc)"
	_modal_close_btn.theme = Palette.app_theme
	_modal_close_btn.focus_mode = Control.FOCUS_NONE
	_modal_close_btn.pressed.connect(hide_modal)
	hdr.add_child(_modal_close_btn)

	vb.add_child(HSeparator.new())

	_modal_body = RichTextLabel.new()
	_modal_body.bbcode_enabled = true
	_modal_body.fit_content = true
	_modal_body.scroll_active = false
	_modal_body.custom_minimum_size = Vector2(580, 120)
	_modal_body.add_theme_font_override("normal_font", Palette.font_ui)
	_modal_body.add_theme_font_override("bold_font", Palette.font_bold)
	_modal_body.add_theme_font_override("mono_font", Palette.font_math)
	_modal_body.add_theme_font_size_override("normal_font_size", 15)
	_modal_body.add_theme_font_size_override("bold_font_size", 15)
	vb.add_child(_modal_body)


func show_hover(title: String, summary: String, anchor_rect: Rect2) -> void:
	if _modal_bg.visible:
		return
	_hover_title.text = I18n.tr_text(title)
	_hover_body.text = I18n.tr_text(summary)
	_hover_card.visible = true
	_hover_active = true
	_hover_card.reset_size()
	call_deferred("_position_hover_card", anchor_rect)


func _position_hover_card(anchor_rect: Rect2) -> void:
	if not _hover_active:
		return
	var vp_sz := get_viewport().get_visible_rect().size
	var card_sz := _hover_card.size
	var x := anchor_rect.position.x - card_sz.x - 10.0
	if x < 12.0:
		x = anchor_rect.end.x + 10.0
	x = clampf(x, 12.0, maxf(12.0, vp_sz.x - card_sz.x - 12.0))
	var y := anchor_rect.position.y - 6.0
	y = clampf(y, 12.0, maxf(12.0, vp_sz.y - card_sz.y - 12.0))
	_hover_card.position = Vector2(x, y)


func hide_hover() -> void:
	_hover_active = false
	_hover_card.visible = false


func show_modal(title: String, full_bbcode: String) -> void:
	hide_hover()
	_modal_title.text = I18n.tr_text(title)
	_modal_body.text = I18n.tr_text(full_bbcode)
	_modal_bg.visible = true
	_modal_card.modulate.a = 0.0
	var tw := create_tween()
	tw.tween_property(_modal_card, "modulate:a", 1.0, 0.16).set_trans(Tween.TRANS_CUBIC)


func hide_modal() -> void:
	_modal_bg.visible = false


func is_modal_open() -> bool:
	return _modal_bg.visible


func _unhandled_input(event: InputEvent) -> void:
	if _modal_bg.visible and event is InputEventKey:
		var ke: InputEventKey = event
		if ke.pressed and ke.keycode == KEY_ESCAPE:
			hide_modal()
			get_viewport().set_input_as_handled()
