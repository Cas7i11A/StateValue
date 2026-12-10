"""Shared, code-native architecture diagram for a slide or standalone exports."""


def draw_architecture(rect, text, link):
    teal, navy, border = '#0A7E80', '#142536', '#D9E3E8'
    text(44, 136, 872, 23, 'Implemented harness around existing serving engines', 15, teal, True)

    rect(266, 167, 298, 237, border=teal)
    text(282, 178, 266, 19, 'OUR PYTHON HARNESS', 11, teal, True)
    rect(620, 167, 296, 237, border=border)
    text(636, 178, 264, 19, 'REUSED SERVING RUNTIME', 11, teal, True)

    rect(44, 201, 190, 76, border=border)
    text(58, 213, 162, 23, 'Frozen workloads', 15, navy, True)
    text(58, 243, 162, 29, 'Token IDs + tool gaps', 11, navy)
    rect(44, 314, 190, 72, border=border)
    text(58, 326, 162, 22, 'Scripted action plan', 13, navy, True)
    text(58, 355, 162, 22, 'Retain / offload / discard', 10, navy)

    rect(282, 207, 266, 78, border=border)
    text(296, 218, 238, 22, 'Replay + measurement runner', 13, navy, True)
    text(296, 248, 238, 32, 'Send requests · time SSE\nCollect metrics · own services', 11, navy)
    rect(282, 313, 266, 73, border=border)
    text(296, 325, 238, 22, 'Cache-control adapter', 14, navy, True)
    text(296, 353, 238, 31, 'GPU reset / CPU clear / retain\nWait idle · verify results', 10.5, navy)

    rect(636, 207, 264, 71, border=border)
    text(650, 218, 236, 23, 'vLLM + GPU prefix cache', 14, navy, True)
    text(650, 248, 236, 24, 'Inference · native block LRU', 11, navy)
    rect(636, 320, 264, 66, border=border)
    text(650, 331, 236, 23, 'LMCache CPU cache', 15, navy, True)
    text(650, 360, 236, 22, '4 GiB · LRU', 11, navy)

    # Data/request flow (navy), explicit control commands (teal).
    link([(234,239),(258,239),(258,242),(282,242)], color=navy)
    link([(234,350),(282,350)], color=teal)
    link([(415,285),(415,313)], color=teal)
    link([(548,237),(636,237)], color=navy, start=True)
    text(568, 214, 60, 16, 'HTTP / SSE', 8, navy)
    link([(548,350),(590,350),(590,262),(636,262)], color=teal)
    link([(590,350),(636,350)], color=teal)

    # Transfers are provided by the existing LMCache connector, not our adapter.
    link([(768,278),(768,320)], color=navy, start=True)
    text(642, 289, 117, 23, 'LMCache connector', 8.5, navy)
    text(786, 283, 105, 31, 'KV store /\nrestore', 10, navy)

    # Separate implemented artifact collection from the future policy hook.
    rect(266, 439, 650, 35, border=border)
    text(280, 448, 622, 21, 'Saved results: timings · cache counters · logs · source snapshots', 12, navy)
    link([(415,404),(415,439)], color=navy)
    link([(768,404),(768,439)], color=navy)
    text(780, 414, 125, 17, 'Metrics + logs', 9, navy)

    rect(44, 427, 190, 47, border=border, dashed=True)
    text(58, 434, 162, 17, 'PLANNED POLICY', 10, teal, True)
    text(58, 453, 162, 18, 'TTL / StateValue · not built', 9, navy)
    link([(139,427),(139,386)], color='#97ADB6', dashed=True)
