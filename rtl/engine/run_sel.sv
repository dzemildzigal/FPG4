// run_sel.sv
//
// One building block: it chooses where the run values come from. A model layer is described by its descriptor entry, a
// single layer run is described by the registers the processing system writes, and both end up on the same twelve
// wires. Nothing else in the design knows which mode it is in.
//
// WHY THIS IS A BLOCK AND NOT TWELVE `assign` LINES. The engine is instantiated in two kinds of testbench: one that
// drives the registers by hand, and one that walks a model through a descriptor table. If each testbench wrote its own
// mux, the bench would prove the bench and the shipped mux would be untested. Both instantiate this file, so the mux
// that ships is the mux that is measured.
//
// WHERE THE SEVEN-DESCRIPTOR-FIELDS-MAP TO THE ENGINE'S PORTS:
//
//     entry field   engine port   what it says
//     d_kb          kb_count      blocks along the reduction axis
//     d_n           n_count       outputs
//     d_m           m_count       rows
//     ac_base       ac_base       first activation block, for a layer above zero
//     wc_base       wc_base       first weight block
//     bias_base     bias_base     first bias word of this layer
//     ac_stride     acc_words     store words this layer writes for one image, which is ac_stride shifted by two
//     p_exp         p_exp         the layer point
//     relu_en       relu_en       the activation
//     enc_en        enc_en        encode this layer's answer for the next layer
//     enc_up        enc_up        the encoder's scale rule, ADR-032
//     last          last          this entry ends the model
//
// AND THE ONE PLACE THE TWO MODES DIFFER IN MEANING RATHER THAN IN VALUE. `last` has no register of its own, because a
// single layer run is always the last layer there is. So `e_last` is one in that mode whatever the entry says. An entry
// that happens to hold a stale `last` bit can therefore never end a single layer run early.
`timescale 1ns/1ps

module run_sel
  import fpg4_pkg::*;
#(
    parameter int unsigned AW = 11
)(
    input  logic              model_en,      // CTRL bit 5: the entry below decides, not the registers

    // ------------------------------------------------------------------ the descriptor entry of this layer
    input  desc_t             desc,

    // ------------------------------------------------------------------ the single layer registers
    input  logic [7:0]        r_kb,
    input  logic [7:0]        r_n,
    input  logic [7:0]        r_m,
    input  logic [AW-1:0]     r_ac,
    input  logic [AW-1:0]     r_wc,
    input  logic [AW-1:0]     r_acc_words,
    input  logic signed [8:0] r_p_exp,
    input  logic              r_relu,
    input  logic              r_enc,
    input  logic              r_up,

    // ------------------------------------------------------------------ what the engine runs on
    output logic [7:0]        e_kb,
    output logic [7:0]        e_n,
    output logic [7:0]        e_m,
    output logic [AW-1:0]     e_ac,
    output logic [AW-1:0]     e_wc,
    output logic [AW-1:0]     e_bias,
    output logic [AW-1:0]     e_acc_words,
    output logic signed [8:0] e_p_exp,
    output logic              e_relu,
    output logic              e_enc,
    output logic              e_up,
    output logic              e_last,
    // THE BATCHED STREAMED-WEIGHT WALK: both reserved descriptor bits set (`order` N outermost, `wsrc` weights in a
    // compact streamed window). The single-layer register path has no batch bit and stays nought.
    output logic              e_wstream
);

    // ONE BLOCK IS FOUR STORE WORDS, so the read out's word count is the block count shifted by two. Shifting by two is
    // wiring and costs no adder. `ac_stride` is ten bits, and the shifted word needs twelve, so the shift is taken at
    // thirteen bits and truncated to the store's address width: the widest layer this can describe writes 2,047 words,
    // which is the whole store.
    logic [12:0] words_from_stride;

    assign words_from_stride = {1'b0, desc.ac_stride, 2'b00};

    assign e_kb        = model_en ? desc.d_kb      : r_kb;
    assign e_n         = model_en ? desc.d_n       : r_n;
    assign e_m         = model_en ? desc.d_m       : r_m;
    assign e_ac        = model_en ? desc.ac_base   : r_ac;
    assign e_wc        = model_en ? desc.wc_base   : r_wc;
    assign e_bias      = model_en ? desc.bias_base : {AW{1'b0}};
    // ADDRESSES, NOT WORDS. `out_stream` counts addresses and sends four words for each. This field used to be the stride in
    // words, so a twelve wide layer asked for forty eight addresses and the stream read three times past the answers. It
    // hid for as long as every packet completed on its LENGTH instead of on its last beat; with a whole batch in one packet
    // the length is no longer a lie detector, because the packet now ends on the last beat by design.
    assign e_acc_words = model_en ? AW'(desc.ac_stride) : r_acc_words;
    assign e_p_exp     = model_en ? desc.p_exp     : r_p_exp;
    assign e_relu      = model_en ? desc.relu_en   : r_relu;
    assign e_enc       = model_en ? desc.enc_en    : r_enc;
    assign e_up        = model_en ? desc.enc_up    : r_up;
    assign e_last      = model_en ? desc.last      : 1'b1;
    assign e_wstream   = model_en ? (desc.wsrc & desc.order) : 1'b0;

endmodule
