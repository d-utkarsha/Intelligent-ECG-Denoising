# ------------------------------------------------------------
# PYNQ-Z2 Live ECG XDC — XADC (Arduino A0), Leads-Off (AR2/AR3), Status LEDs
# Clock & Reset come internally from Zynq PS7 (FCLK_CLK0 @ 50 MHz)
# ------------------------------------------------------------

# PYNQ-Z2 Arduino Analog A0 -> Zynq XADC VAUX1 (via onboard 3.3V -> 1.0V divider)
set_property -dict { PACKAGE_PIN E17   IOSTANDARD LVCMOS33 } [get_ports { vauxp1 }]; # Sch=ar_an0_p
set_property -dict { PACKAGE_PIN D18   IOSTANDARD LVCMOS33 } [get_ports { vauxn1 }]; # Sch=ar_an0_n

# AD8232 Leads-Off Detection Digital Inputs (3.3V CMOS)
# Wire AD8232 LO- -> PYNQ-Z2 Arduino AR2 (U13)
# Wire AD8232 LO+ -> PYNQ-Z2 Arduino AR3 (V13)
# PULLUP ensures unplugged/unpowered AD8232 reads HIGH (1 = Leads-Off / Disconnected)
set_property -dict { PACKAGE_PIN U13   IOSTANDARD LVCMOS33   PULLUP true } [get_ports { lo_minus }]; # Arduino AR2
set_property -dict { PACKAGE_PIN V13   IOSTANDARD LVCMOS33   PULLUP true } [get_ports { lo_plus }];  # Arduino AR3

# Green LEDs (LD0..LD3)
set_property -dict { PACKAGE_PIN R14   IOSTANDARD LVCMOS33 } [get_ports { led[0] }];
set_property -dict { PACKAGE_PIN P14   IOSTANDARD LVCMOS33 } [get_ports { led[1] }];
set_property -dict { PACKAGE_PIN N16   IOSTANDARD LVCMOS33 } [get_ports { led[2] }];
set_property -dict { PACKAGE_PIN M14   IOSTANDARD LVCMOS33 } [get_ports { led[3] }];

# RGB LED LD4 (Red = Leads-Off, Green = Connected/Live, Blue = Replay Mode)
set_property -dict { PACKAGE_PIN N15   IOSTANDARD LVCMOS33 } [get_ports { led4_r }];
set_property -dict { PACKAGE_PIN G17   IOSTANDARD LVCMOS33 } [get_ports { led4_g }];
set_property -dict { PACKAGE_PIN L15   IOSTANDARD LVCMOS33 } [get_ports { led4_b }];

# RGB LED LD5 (Cyan blink = ARM AI / Streamer Active)
set_property -dict { PACKAGE_PIN M15   IOSTANDARD LVCMOS33 } [get_ports { led5_r }];
set_property -dict { PACKAGE_PIN L14   IOSTANDARD LVCMOS33 } [get_ports { led5_g }];
set_property -dict { PACKAGE_PIN G14   IOSTANDARD LVCMOS33 } [get_ports { led5_b }];
