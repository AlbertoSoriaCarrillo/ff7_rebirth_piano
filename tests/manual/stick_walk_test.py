import time
import vgamepad as vg

pad = vg.VDS4Gamepad()
pad.reset(); pad.update()
time.sleep(1)

print("→ Avanza (stick arriba)")
pad.left_joystick(x_value=0, y_value=-32767); pad.update()
time.sleep(2)

print("→ Izquierda (stick izquierda)")
pad.left_joystick(x_value=-32767, y_value=0); pad.update()
time.sleep(2)

print("→ Pulsa X")
pad.press_button(button=vg.DS4_BUTTONS.DS4_BUTTON_CROSS); pad.update()
time.sleep(1)
pad.release_button(button=vg.DS4_BUTTONS.DS4_BUTTON_CROSS); pad.update()

print("→ Vuelve al centro")
pad.left_joystick(x_value=0, y_value=0); pad.update()
print("Test terminado")
