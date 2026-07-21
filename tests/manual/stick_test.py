import time
import vgamepad as vg

pad = vg.VDS4Gamepad()  # DualShock 4 virtual
pad.reset(); pad.update(); time.sleep(0.5)

# Mueve el stick izq a la derecha 1s y vuelve al centro
pad.left_joystick(x_value=32767, y_value=0); pad.update()
time.sleep(1.0)
pad.left_joystick(x_value=0, y_value=0); pad.update()
print("Stick test OK (DS4)")
