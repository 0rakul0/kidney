import csv
from pathlib import Path
p=Path('results/native_capsule_04/pseudomasks')
dest=Path('docs/experimentos/cortex_nativo')
notes="""Pequeno fragmento novo dentro da faixa inferior. Persiste uma ilha distante no alto.
O córtex voltou a ser previsto, mas só no centro da faixa fina.
Contorno recuperado sobre a faixa inferior. O fragmento superior desapareceu.
Duas ilhas no alto e ausência na região inferior da curva.
Redução da extensão excessiva à esquerda. Ainda há deslocamento para baixo.
Ilha à esquerda e cobertura restrita à ponta superior direita.
Quase toda a faixa direita continua ausente.
Previsão muito maior que a faixa anotada no alto à direita.
Divergência nas duas extremidades e extensão no centro.
Arco deslocado para baixo, com fragmentos isolados nas laterais.
Excesso no alto à direita e ausência ao longo da lateral esquerda.
Pequenos fragmentos interrompidos sobre a faixa fina.
Extensão excessiva para a esquerda da referência curta.
Deslocamento para a esquerda e extensão inferior sem correspondência.
Falta a maior parte da referência no alto à esquerda.
Contorno interrompido no arco superior, com perda da lateral esquerda.
Ilha isolada à esquerda e falta do trecho que desce à direita.
Extensão superior direita sem correspondência e perda no canto inferior.
Cobertura parcial, deslocada para o interior da curva.
Excesso na ponta superior e falha na extensão inferior direita.
Apenas o trecho superior é coberto. Há uma ilha à esquerda.
Recupera a curva na parte inferior esquerda e melhora o alinhamento no alto.
Faixa superior mais extensa que a anotação. Falta o trecho inferior esquerdo.
Ilha central e ausência na porção inferior esquerda do arco.
Faixa prevista abaixo da referência na parte central.
A previsão continua à direita após o fim da anotação.
Perda da curva inferior esquerda e cobertura parcial do arco superior.
Fragmento isolado à esquerda e pouca cobertura das extremidades.
Faixa interrompida em duas regiões, com falha na ponta inferior.
Arco incompleto à esquerda, com extensão à direita.
Recupera um segmento extenso da lateral direita.
Cobertura parcial do arco central, com ausência nas duas pontas.
Pequeno ganho na ponta esquerda. Persistem falhas nas duas extremidades.""".splitlines()
rows=list(csv.DictReader(open(p/'audit33.csv')))
assert len(rows)==len(notes)==33
page=(p/'33.html').read_text(encoding='utf8')
for i,(r,note) in enumerate(zip(rows,notes),1):
    assert int(r['original_rank'])==i
    r['observacao_visual']=note
    key=f'<section><b>{i:02} '
    assert key in page
    page=page.replace(key,f'<section id="caso{i}"><p>{note}</p><b>{i:02} ')
page=page.replace('Revisão técnica sem alteração dos rótulos manuais.', 'Revisão visual assistida por IA da versão 04. A ordem segue o Dice inicial sem arredondamento. Os rótulos originais foram preservados. As observações aguardam revisão especializada.')
(p/'revisao33.html').write_text(page,encoding='utf8')
with (dest/'revisao_visual_33.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(sum(float(r['change'])>0 for r in rows),sum(float(r['change'])<0 for r in rows))
