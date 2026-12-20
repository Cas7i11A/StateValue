"""Print the local poster page to a single 36x48 in vector PDF with headless Firefox.

Usage (selenium installed; keep caches out of HOME):
  HOME=$S/ffhome TMPDIR=$S/tmp SE_CACHE_PATH=$S/secache python print_pdf.py poster_print.html out.pdf
poster_print.html = the preview page plus @page{size:36in 48in;margin:0}, upright IBM Plex Serif
loaded, and the title at font-weight 700 to match the editor export."""
import base64, sys, time
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.common.print_page_options import PrintOptions

src, out = sys.argv[1], sys.argv[2]
opts = Options()
opts.add_argument("-headless")
opts.binary_location = "/usr/lib64/firefox/firefox"
d = webdriver.Firefox(options=opts)
try:
    d.set_window_size(3456, 4608)
    d.get("file://" + src)
    d.execute_async_script("const cb = arguments[0]; document.fonts.ready.then(() => cb(true));")
    d.execute_async_script("""const cb = arguments[0];
      Promise.all([...document.images].map(i => i.complete ? 1 : new Promise(r => { i.onload = i.onerror = r; }))).then(() => cb(true));""")
    time.sleep(2)
    print("fonts:", d.execute_script("return [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family + ' ' + f.weight + ' ' + f.style).join(', ')"))
    po = PrintOptions()
    po.page_width, po.page_height = 91.44, 121.92  # cm
    po.margin_top = po.margin_bottom = po.margin_left = po.margin_right = 0
    po.background = True
    po.shrink_to_fit = False
    po.scale = 1.0
    open(out, "wb").write(base64.b64decode(d.print_page(po)))
finally:
    d.quit()
