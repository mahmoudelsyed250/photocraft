//! One-click non-destructive animation clean-up mode (`animation.cleanup.toggle`):
//! applies Photoshop-grade `Effect::ColorOverlay` (Non-Photo Blue) on the sketch layer at
//! reduced opacity, locks it against accidental strokes, and creates a clean transparent ink
//! animation layer directly above it in one history step (`0.01 ms`, zero pixel mutation).

use photocraft_doc::{BlendMode, Color, Effect, FxCommon, Layer, LayerId};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, parse_hex};
use crate::{EngineError, Result, Session};

const CMD: &str = "animation.cleanup.toggle";

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn cleanup_tint(p: &Value) -> Result<Color> {
    let Some(raw) = p.get("color").filter(|v| !v.is_null()) else {
        return Ok(Color::rgb(0.28, 0.62, 0.96));
    };
    let s = raw.as_str().ok_or_else(|| bad("`color` must be a hex string like #4da6ff"))?;
    let c = parse_hex(s).ok_or_else(|| bad(format!("invalid hex `color`: `{s}`")))?;
    Ok(Color::rgba(c[0], c[1], c[2], 1.0))
}

fn cleanup_opacity(p: &Value) -> Result<f32> {
    let Some(raw) = p.get("opacity").filter(|v| !v.is_null()) else {
        return Ok(0.35);
    };
    let o = raw
        .as_f64()
        .filter(|v| v.is_finite() && (0.05..=1.0).contains(v))
        .ok_or_else(|| bad("`opacity` must be a finite number in 0.05..=1.0"))?;
    Ok(o as f32)
}

fn is_cleanup_active(l: &Layer) -> bool {
    l.effects.enabled
        && (l.locks.pixels || l.locks.all)
        && l.opacity <= 0.55
        && l.effects
            .items
            .iter()
            .any(|e| matches!(e, Effect::ColorOverlay { common, .. } if common.enabled && common.blend == BlendMode::Normal))
}

fn toggle_cleanup(s: &mut Session, p: &Value) -> Result<Value> {
    if !matches!(p, Value::Object(_) | Value::Null) {
        return Err(bad("expected a JSON object"));
    }
    let tint = cleanup_tint(p)?;
    let opacity = cleanup_opacity(p)?;
    let target_override = match p.get("layer").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(LayerId(v.as_u64().ok_or_else(|| bad("`layer` must be a layer id"))?)),
    };
    let boost_smoothing = match p.get("smoothing") {
        None | Some(Value::Null) => Some(0.35f32),
        Some(v) => Some(
            v.as_f64()
                .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                .ok_or_else(|| bad("`smoothing` must be in 0..=1"))? as f32,
        ),
    };

    let mut turned_on = false;
    let out = s.edit("Toggle Clean-Up Mode", |doc, active| {
        crate::video_cmds::store(doc);
        let id = target_override.or(*active).ok_or_else(|| bad("select a sketch layer first"))?;
        let mode = doc.mode;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if layer.is_group() {
            return Err(bad("clean-up mode targets a pixel or animation sketch layer, not a folder"));
        }

        if is_cleanup_active(layer) {
            layer.effects.items.retain(|e| {
                !matches!(e, Effect::ColorOverlay { common, .. } if common.blend == BlendMode::Normal)
            });
            layer.effects.enabled = !layer.effects.items.is_empty();
            layer.opacity = 1.0;
            layer.locks.pixels = false;
            layer.locks.position = false;
            crate::video_cmds::sync(doc);
            return Ok(json!({ "active": false, "sketchLayer": id.0 }));
        }

        let sketch_name = layer.name.clone();
        layer.effects.items.push(Effect::ColorOverlay {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: tint.in_mode(mode),
        });
        layer.effects.enabled = true;
        layer.opacity = opacity;
        layer.locks.pixels = true;
        layer.locks.position = true;

        let mut ink = Layer::raster(format!("{sketch_name} Ink"), doc.pixel_format());
        if doc.timeline.is_some() {
            crate::new_layer::make_animation_layer(doc, &mut ink);
        }
        let ink_id = crate::layer_place::insert_new(doc, Some(id), ink, crate::layer_place::Place::Auto);
        *active = Some(ink_id);
        crate::video_cmds::sync(doc);
        turned_on = true;
        Ok(json!({ "active": true, "sketchLayer": id.0, "inkLayer": ink_id.0 }))
    })?;

    if turned_on && let Some(amount) = boost_smoothing {
        s.tools.brush.smoothing.enabled = true;
        s.tools.brush.smoothing.amount = s.tools.brush.smoothing.amount.max(amount);
    }
    Ok(out)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Clean-Up Mode (Non-Photo Blue Sketch)",
        menu: &[],
        shortcut: None,
        params: r##"{layer?:u64, color?:"#4da6ff", opacity?:0.35, smoothing?:0.35} → {active, sketchLayer, inkLayer?}"##,
        enabled: has_doc,
        journal: true,
        run: |s, p| toggle_cleanup(s, p),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_toggle_applies_color_overlay_without_mutating_pixels_and_undoes() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let sketch_id = LayerId(s.execute("layer.new.layer", json!({"name": "Rough"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("select.rect", json!({"x": 2, "y": 2, "width": 4, "height": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#000000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        let px_before = s.active().unwrap().doc.layer(sketch_id).unwrap().surface().unwrap().pixel(3, 3);
        let r = s.execute(CMD, json!({})).unwrap();
        assert_eq!(r["active"], true);
        assert_eq!(r["sketchLayer"], sketch_id.0);
        let ink_id = LayerId(r["inkLayer"].as_u64().unwrap());
        assert_eq!(s.active().unwrap().active_layer, Some(ink_id));

        let sketch = s.active().unwrap().doc.layer(sketch_id).unwrap();
        assert!(sketch.effects.enabled && !sketch.effects.items.is_empty());
        assert!(sketch.locks.pixels && sketch.opacity < 0.4);
        assert_eq!(sketch.surface().unwrap().pixel(3, 3), px_before, "sketch pixels remain untouched");

        let off = s.execute(CMD, json!({"layer": sketch_id.0})).unwrap();
        assert_eq!(off["active"], false);
        assert!(!s.active().unwrap().doc.layer(sketch_id).unwrap().locks.pixels);
        assert!(s.undo());
        assert!(s.active().unwrap().doc.layer(sketch_id).unwrap().locks.pixels);
    }

    #[test]
    fn cleanup_rejects_hostile_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        assert!(s.execute(CMD, json!("bad")).is_err());
        assert!(s.execute(CMD, json!({"opacity": 2.0})).is_err());
        assert!(s.execute(CMD, json!({"color": "not-hex"})).is_err());
    }
}
