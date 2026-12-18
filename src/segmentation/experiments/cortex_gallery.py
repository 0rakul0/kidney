"""Create a local review index. The markup never sends data to a server."""
import csv
from html import escape


def write_gallery(folder, rows):
    rows = [row.copy() for row in rows]
    table = []
    for row in rows:
        rank = int(row["rank"])
        flags = []
        if not int(row["both"]):
            flags.append("sem segundo contorno")
        else:
            if float(row["dice"]) < .5:
                flags.append("Dice abaixo de 0,50")
            areas = [int(row["pixels_1"]), int(row["pixels_2"])]
            if max(areas) >= 2*min(areas):
                flags.append("áreas diferem por fator de 2 ou mais")
        if float(row["outside"]) > .05:
            flags.append("mais de 5% fora da cápsula manual")
        row["review_reason"] = ", ".join(flags)
        idx = (rank-1)//12
        row["sheet"] = f"review/{idx:02}.png"
        score = f'{float(row["dice"]):.3f}'.replace(".",",") if int(row["both"]) else "–"
        group = "Treino" if row["split"] == "train" else "Validação"
        note = row["review_reason"] or "Sem alerta"
        table.append(f'<tr data-alert="{int(bool(flags))}" data-group="{row["split"]}">'
                     f'<td><a href="#s{idx}">{rank:03}</a></td><td>{group}</td>'
                     f'<td>{escape(row["filename"])}</td><td>{score}</td><td>{escape(note)}</td></tr>')
    with (folder/"fila_cortex.csv").open("w",newline="",encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = """<!doctype html><html lang="pt-BR"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Revisão das máscaras do córtex</title>
    <style>
    body{font:16px/1.45 system-ui;color:#123549;margin:32px auto;max-width:1100px;padding:0 20px}
    table{border-collapse:collapse;width:100%}td,th{text-align:left;border-bottom:1px solid #d4e3eb;padding:8px}
    th{background:#123549;color:white;position:sticky;top:0}a{color:#006656;font-weight:600}
    img{width:100%}h2{margin-top:42px}select,input{font:inherit;padding:6px;margin:4px 8px 4px 0}
    tr:hover td{background:#eef8f7}label{display:inline-block}figure{margin:24px 0}
    </style>
    <h1 id="topo">Revisão das máscaras do córtex</h1>
    <p>O amarelo mostra o anotador 1 e o azul-claro mostra o anotador 2. Onde os limites coincidem, o azul cobre o amarelo. D representa o Dice entre as máscaras finais. A triagem não determina qual contorno está correto.</p>
    <p>Selecione o número do caso para ver a sobreposição. <a href="fila_cortex.csv">Abrir fila completa em CSV</a></p>
    <label>Conjunto <select id="split"><option value="">Todos</option><option value="train">Treino</option>
    <option value="val">Validação</option></select></label>
    <label><input type="checkbox" checked id="alerts">Só alertas</label>
    <label>Buscar <input id="filter" type="search" placeholder="Caso, nome ou motivo"></label>
    <p id="count"></p>
    <table><thead><tr><th>Caso</th><th>Grupo</th><th>Arquivo</th><th>Dice</th><th>Motivo da revisão</th></tr></thead><tbody>"""
    script = """</tbody></table><script>
    const get=id=>document.getElementById(id);
    function update(){
      let n=0;
      for(const row of document.querySelectorAll('tbody tr')){
        row.hidden=(get('alerts').checked && row.dataset.alert==='0') ||
           (get('split').value && row.dataset.group!==get('split').value) ||
           !row.textContent.toLowerCase().includes(get('filter').value.toLowerCase());
        if(!row.hidden)n++;
      }
      get('count').textContent=n+' casos na seleção';
    }
    document.addEventListener('input',update);update();
    </script>"""
    figures = [f'<figure id="s{i}"><h2>Casos {12*i+1} a {min(len(rows),12*i+12)}</h2>'
               f'<a href="#topo">Voltar à fila</a> · <a href="review/{i:02}.png">Abrir prancha</a>'
               f'<img loading="lazy" src="review/{i:02}.png" alt="Contornos do córtex, prancha {i+1}"></figure>'
               for i in range((len(rows)+11)//12)]
    (folder/"revisao.html").write_text(header+"".join(table)+script+"".join(figures)+"</html>",encoding="utf8")
