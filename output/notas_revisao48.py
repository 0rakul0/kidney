import csv
from pathlib import Path
root=Path('results/native_capsule_02/pseudomasks')
remarks="""Recupera parte do arco superior. Persistem ilhas na parte inferior esquerda.
Pequeno fragmento no alto à direita, afastado da referência inferior.
O arco superior agora acompanha a maior parte da faixa anotada.
Surge cobertura no alto. Falta a extensão inferior esquerda.
Dois fragmentos sobre o arco, com descontinuidade central.
Contorno deslocado para baixo e fragmento isolado à direita.
Maior cobertura na porção superior direita. Persiste falha central.
Tem boa extensão à direita, mas falta toda a ponta inferior esquerda.
Prevê principalmente a faixa esquerda. Falta quase toda a direita.
Recupera o alto e mantém falha na lateral esquerda.
Contorno concentrado no alto à esquerda. Falta o arco inferior.
Sem sobreposição. O fragmento anterior na faixa inferior desapareceu.
Faixa superior parcial e pequeno fragmento na ponta inferior.
Recuperação do arco superior e da lateral esquerda.
Recupera a ponta inferior esquerda. Extrapola no alto à direita.
Melhor alinhamento no trecho inferior da faixa estreita.
Recupera parte da faixa curva, sem alcançar a ponta superior.
Boa cobertura no alto à direita, com lacuna no lado esquerdo.
Extensão excessiva para a esquerda e pouca cobertura da referência.
Previsão alongada demais para a esquerda.
Cobertura parcial nas laterais e extensão para o centro superior.
Persistem dois fragmentos na faixa oblíqua.
Recupera boa parte do arco à esquerda. Resta lacuna no alto.
Fragmento isolado no lado esquerdo. Falta a ponta inferior direita.
Cobre parte da faixa à esquerda e se prolonga para a direita.
Melhor cobertura da lateral esquerda, com excesso no alto.
Expansão na parte superior esquerda. Falta a lateral direita.
Contorno superior mais próximo da referência, ainda incompleto nas pontas.
A previsão permanece estreita na faixa superior.
A faixa oblíqua agora acompanha as duas extremidades.
Sem pixels de córtex previstos. Prioridade para conferência.
Ilha central fora da referência e ausência da parte inferior esquerda.
Recupera a faixa no alto à esquerda. Há ilhas à direita.
Melhora ao longo da lateral esquerda. Excesso na ponta superior direita.
A previsão acompanha a parte superior e alcança a ponta inferior direita.
Ajuste parcial do arco no alto, com excesso lateral.
Preenche melhor a parte superior e a curva esquerda.
Faixa deslocada para baixo na região central.
Melhora da cobertura à esquerda. Restam lacunas no alto.
Recupera o trecho superior, com extensão indevida para a esquerda.
Faixa se estende além da referência à direita.
A curvatura da previsão acompanha melhor a referência.
Ponta inferior direita ainda fragmentada.
Excesso importante à esquerda e embaixo da pequena faixa superior direita.
Maior extensão acompanhando o arco superior.
O arco fica mais estreito no alto. Persiste falha à esquerda.
Pequena melhora no alto à esquerda. Excesso à direita.
Melhora na porção superior esquerda e mantém lacuna inferior.""".splitlines()
rows=list(csv.DictReader(open(root/'audit48.csv')))
assert len(remarks)==len(rows)==48
page=(root/'48.html').read_text(encoding='utf8')
for i,(r,note) in enumerate(zip(rows,remarks),1):
    assert int(r['original_rank'])==i
    r['observacao_visual']=note
    key=f'<section><b>{i:02} '
    assert key in page
    page=page.replace(key,f'<section id="caso{i}"><p>{note}</p><b>{i:02} ')
page=page.replace('Revisão técnica sem alteração dos rótulos manuais.', 'Revisão visual assistida por IA, sem alteração dos rótulos manuais. As categorias são sinais para triagem. Não houve validação clínica.')
(root/'revisao48.html').write_text(page,encoding='utf8')
with open('docs/experimentos/confianca_nativa/revisao_visual_48.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
