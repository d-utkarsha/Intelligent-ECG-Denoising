# ============================================================================
# Vivado 2018.2 Tcl Build Script — Live AD8232 + XADC + ECG Denoising System
# Target: PYNQ-Z2 (xc7z020clg400-1)
# Generates:
#   FPGA_LIVE/bitstream/ecg_live_system.bit
#   FPGA_LIVE/bitstream/ecg_live_system.hwh
#   FPGA_LIVE/bitstream/power_report.rpt
#   FPGA_LIVE/bitstream/utilization_report.rpt
#
# Run from FPGA_LIVE directory:
#   C:\Xilinx\Vivado\2018.2\bin\vivado.bat -mode batch -source build_live_pynqz2.tcl
# ============================================================================

set script_dir [file dirname [file normalize [info script]]]
set src_dir    [file join $script_dir "src"]
set xdc_file   [file join $script_dir "constraints" "pynqz2_live.xdc"]
set proj_dir   [file join $::env(TEMP) "fpga_ecg_live_pynqz2"]
set out_dir    [file join $script_dir "bitstream"]

file mkdir $out_dir

# 1. Create clean Vivado project targeting PYNQ-Z2
create_project -force fpga_ecg_live_pynqz2 $proj_dir -part xc7z020clg400-1

# 2. Add RTL sources & constraints
add_files -fileset sources_1 [list \
    [file join $src_dir "biquad_df2t.v"] \
    [file join $src_dir "hpf_bw.v"] \
    [file join $src_dir "notch_pli.v"] \
    [file join $src_dir "hpf_ma.v"] \
    [file join $src_dir "top_ecg_denoise.v"] \
    [file join $src_dir "xadc_sampler_128hz.v"] \
    [file join $src_dir "sample_fifo_sync.v"] \
    [file join $src_dir "axi_live_ctrl.v"] \
    [file join $src_dir "ecg_live_system.v"] \
]
add_files -fileset constrs_1 $xdc_file
update_compile_order -fileset sources_1

# 3. Create Block Design
set bd_name "ecg_live_bd"
create_bd_design $bd_name

# 4. Instantiate Zynq7 Processing System (ARM + DDR + FIXED_IO)
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} \
    [get_bd_cells processing_system7_0]

set_property -dict [list \
    CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {50.000000} \
    CONFIG.PCW_FPGA_FCLK0_ENABLE {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {20} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
] [get_bd_cells processing_system7_0]

# 5. Instantiate XADC Wizard (DRP mode, Continuous Sequencer, VAUX1 = Arduino A0)
create_bd_cell -type ip -vlnv xilinx.com:ip:xadc_wiz:3.3 xadc_wiz_0
set_property -dict [list \
    CONFIG.INTERFACE_SELECTION {ENABLE_DRP} \
    CONFIG.SEQUENCER_MODE {Continuous} \
    CONFIG.ADC_CONVERSION_RATE {250} \
    CONFIG.DCLK_FREQUENCY {20} \
    CONFIG.XADC_STARUP_SELECTION {channel_sequencer} \
    CONFIG.CHANNEL_ENABLE_VAUXP1_VAUXN1 {true} \
    CONFIG.CHANNEL_ENABLE_VP_VN {false} \
    CONFIG.ENABLE_RESET {true} \
    CONFIG.OT_ALARM {false} \
    CONFIG.USER_TEMP_ALARM {false} \
    CONFIG.VCCAUX_ALARM {false} \
    CONFIG.VCCINT_ALARM {false} \
] [get_bd_cells xadc_wiz_0]

# 6. Instantiate Live ECG System RTL as Block Design module reference
create_bd_cell -type module -reference ecg_live_system ecg_live_system_0

# 7. Auto-connect AXI4-Lite slave to Zynq M_AXI_GP0
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/processing_system7_0/M_AXI_GP0} Slave {/ecg_live_system_0/s_axi} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins ecg_live_system_0/s_axi]

# 8. Connect 50 MHz FCLK_CLK0 and active-low/active-high resets explicitly
set clk_net [get_bd_nets -of_objects [get_bd_pins processing_system7_0/FCLK_CLK0]]
foreach p {ecg_live_system_0/clk ecg_live_system_0/s_axi_aclk xadc_wiz_0/dclk_in} {
    set pin_obj [get_bd_pins $p]
    if {[get_bd_nets -quiet -of_objects $pin_obj] eq ""} {
        connect_bd_net -net $clk_net $pin_obj
    }
}

set proc_rst [lindex [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}] 0]
if {$proc_rst eq ""} {
    error "proc_sys_reset cell not found in Block Design!"
}
set rstn_net [get_bd_nets -quiet -of_objects [get_bd_pins ${proc_rst}/peripheral_aresetn]]
foreach p {ecg_live_system_0/s_axi_aresetn ecg_live_system_0/rst_n} {
    set pin_obj [get_bd_pins $p]
    if {[get_bd_nets -quiet -of_objects $pin_obj] eq ""} {
        if {$rstn_net ne ""} {
            connect_bd_net -net $rstn_net $pin_obj
        } else {
            connect_bd_net [get_bd_pins ${proc_rst}/peripheral_aresetn] $pin_obj
        }
    }
}

if {[get_bd_pins -quiet xadc_wiz_0/reset_in] ne ""} {
    connect_bd_net [get_bd_pins ${proc_rst}/peripheral_reset] [get_bd_pins xadc_wiz_0/reset_in]
}

# 9. Connect XADC DRP bus between xadc_wiz_0 and ecg_live_system_0
connect_bd_net [get_bd_pins ecg_live_system_0/xadc_daddr] [get_bd_pins xadc_wiz_0/daddr_in]
connect_bd_net [get_bd_pins ecg_live_system_0/xadc_den]   [get_bd_pins xadc_wiz_0/den_in]
connect_bd_net [get_bd_pins ecg_live_system_0/xadc_dwe]   [get_bd_pins xadc_wiz_0/dwe_in]
connect_bd_net [get_bd_pins ecg_live_system_0/xadc_di]    [get_bd_pins xadc_wiz_0/di_in]
connect_bd_net [get_bd_pins xadc_wiz_0/do_out]            [get_bd_pins ecg_live_system_0/xadc_do]
connect_bd_net [get_bd_pins xadc_wiz_0/drdy_out]          [get_bd_pins ecg_live_system_0/xadc_drdy]

# 10. Expose external analog VAUX1 (Arduino A0), Leads-Off inputs, and LEDs
foreach pin_pair {{xadc_wiz_0/vauxp1 vauxp1} {xadc_wiz_0/vauxn1 vauxn1} {ecg_live_system_0/lo_plus lo_plus} {ecg_live_system_0/lo_minus lo_minus}} {
    set bd_pin [lindex $pin_pair 0]
    set ext_name [lindex $pin_pair 1]
    make_bd_pins_external [get_bd_pins $bd_pin]
    set created [lindex [get_bd_ports -of_objects [get_bd_nets -of_objects [get_bd_pins $bd_pin]]] 0]
    if {$created ne ""} {
        set_property name $ext_name $created
    }
}

foreach port_name {led led4_r led4_g led4_b led5_r led5_g led5_b} {
    make_bd_pins_external [get_bd_pins ecg_live_system_0/$port_name]
    set ext_port [get_bd_ports ${port_name}_0]
    if {$ext_port ne ""} {
        set_property name $port_name $ext_port
    }
}

# 11. Validate and save Block Design (force 64K AXI range so Linux mmap never hits 4GB OOM!)
assign_bd_address
set seg [get_bd_addr_segs -quiet processing_system7_0/Data/SEG_ecg_live_system_0_reg0]
if {$seg eq ""} {
    set seg [lindex [get_bd_addr_segs -of_objects [get_bd_addr_spaces processing_system7_0/Data] -filter {NAME =~ "*ecg_live*"}] 0]
}
if {$seg ne ""} {
    set_property range 64K $seg
}
validate_bd_design
save_bd_design

# 12. Generate HDL Wrapper & Run Synthesis / Implementation / Bitstream
set bd_file [get_files ${bd_name}.bd]
make_wrapper -files $bd_file -top
set wrapper_file [file join $proj_dir "fpga_ecg_live_pynqz2.srcs" "sources_1" "bd" $bd_name "hdl" "${bd_name}_wrapper.v"]
add_files -norecurse $wrapper_file
set_property top ${bd_name}_wrapper [current_fileset]
update_compile_order -fileset sources_1

generate_target all $bd_file
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    error "Synthesis failed!"
}

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "Implementation / write_bitstream failed!"
}

# 13. Export Bitstream, HWH, Power & Utilization reports
set bit_src [file join $proj_dir "fpga_ecg_live_pynqz2.runs" "impl_1" "${bd_name}_wrapper.bit"]
set hwh_src [file join $proj_dir "fpga_ecg_live_pynqz2.srcs" "sources_1" "bd" $bd_name "hw_handoff" "${bd_name}.hwh"]

file copy -force $bit_src [file join $out_dir "ecg_live_system.bit"]
file copy -force $hwh_src [file join $out_dir "ecg_live_system.hwh"]

open_run impl_1
report_power -file [file join $out_dir "power_report.rpt"]
report_utilization -file [file join $out_dir "utilization_report.rpt"]

puts "============================================================"
puts "LIVE FPGA BUILD SUCCEEDED!"
puts "  Bitstream: [file join $out_dir ecg_live_system.bit]"
puts "  Handoff:   [file join $out_dir ecg_live_system.hwh]"
puts "  Power Rpt: [file join $out_dir power_report.rpt]"
puts "  Util Rpt:  [file join $out_dir utilization_report.rpt]"
puts "============================================================"
