class_name LabBase
extends Control
## Base class for every interactive AI visualization lab across all 5 Acts.
## Connects uniformly to the MainShell and the persistent FormulaDock.

signal formula_updated(spec: Dictionary)
signal symbol_highlighted(symbol_key: String, duration: float)
signal status_hint_changed(hint_text: String)

var sidebar_panel: Control = null


func get_lab_id() -> String:
	return "base"


func get_lab_title() -> String:
	return "未命名实验"


func get_lab_subtitle() -> String:
	return ""


## Keyboard shortcut: Space / Right arrow -> advance one didactic step
func step_forward() -> void:
	pass


## Keyboard shortcut: R -> reset lab to clean default state
func reset_lab() -> void:
	pass


## Presentation mode toggle (P): hide/show right control panel for full-stage focus
func set_presentation_mode(clean_stage: bool) -> void:
	if sidebar_panel != null:
		sidebar_panel.visible = not clean_stage


## Emit formula spec to FormulaDock (with optional '?' teaching breakdown)
func emit_formula(title: String, tokens: Array, live_sub: String, legend: String = "", help_summary: String = "", help_detail: String = "") -> void:
	formula_updated.emit({
		"title": title,
		"tokens": tokens,
		"live_sub": live_sub,
		"legend": legend,
		"help_summary": help_summary,
		"help_detail": help_detail
	})


## Trigger highlight pulse on one formula symbol key (e.g. "w", "eta", "grad")
func pulse_symbol(symbol_key: String, duration: float = 0.75) -> void:
	symbol_highlighted.emit(symbol_key, duration)
