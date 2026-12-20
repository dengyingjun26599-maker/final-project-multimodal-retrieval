const $ = s => document.querySelector(s)
const file = $('input[type=file]'), modal = $('dialog'), tabs = document.querySelectorAll('nav button')
let collection = 'demo', loading = false, request = 0
let photos = [], upload = false, revision = 0
const number = n => String(n).padStart(2,'0')

function show(rows, data) {
  $('h2').textContent = data ? (upload ? '匹配说明' : '匹配图片') : '全部图文'
  $('small').textContent = data ? rows.length+' / '+photos.length+' 条　·　'+data.ms+' ms' : photos.length+' 张图片'
  $('#cards').replaceChildren()
  rows.forEach((row,i)=>{
    const card = document.createElement('button')
    card.className = 'card'
    const img = new Image()
    img.src = row.img
    img.alt = row.text
    const label = document.createElement('strong')
    label.textContent = (data ? '#'+(i+1)+'　' : '')+'行 '+number(row.id)
    card.append(img,label)
    if(data){
      const score = document.createElement('span')
      score.textContent = row.score.toFixed(4)
      label.append(score)
      if(upload){
        const p = document.createElement('p')
        p.textContent = row.text
        card.append(p)
      }
    }
    card.onclick = ()=>{
      $('dialog img').src = row.img
      $('dialog p').textContent = row.text
      modal.showModal()
    }
    $('#cards').append(card)
  })
  $('article').hidden = !data
  if(data) $('#chart').style.minWidth = data.scores.length>15 ? '1000px' : ''
  if(data) $('#chart').src = 'data:image/png;base64,'+data.chart
}
$('dialog button').onclick = ()=>modal.close()
function reset(){
  revision++
  $('[role=status]').textContent = ''
  show(photos)
}
tabs.forEach((tab,i)=>tab.onclick=()=>{
  upload = !!i
  tabs.forEach(b=>b.classList.toggle('active',b===tab))
  $('#q').disabled = $('#q').hidden = $('#examples').hidden = upload
  file.disabled = $('#pick').hidden = !upload
  file.required = upload
  reset()
})
file.onchange = ()=>{
  reset()
  const img = $('#preview'), f = file.files[0]
  URL.revokeObjectURL(img.src)
  img.hidden = !f
  $('#pick span').textContent = f ? f.name : '选择图片'
  if(f) img.src = URL.createObjectURL(f)
}
$('#q').oninput = reset
document.querySelectorAll('#examples button').forEach(b=>b.onclick=()=>{
  $('#q').value = b.textContent
  $('form').requestSubmit()
})
$('form').onsubmit = async e=>{
  e.preventDefault()
  if(loading || $('#go').disabled) return
  const id = ++revision, body = new FormData()
  body.append('collection',collection)
  body.append('k',$('#k').value)
  if(upload) body.append('image',file.files[0])
  else body.append('q',$('#q').value)
  $('#go').disabled = true
  $('#go').textContent = '检索中…'
  $('[role=status]').textContent = ''
  try{
    const res = await fetch('/search',{method:'POST',body})
    const data = await res.json()
    if(!res.ok) throw Error(typeof data.detail==='string'?data.detail:'请检查输入')
    if(id===revision) show(data.results,data)
  } catch(err){
    if(id===revision){reset();$('[role=status]').textContent = err.message}
  } finally {
    $('#go').disabled = loading
    $('#go').textContent = '检索 ↗'
  }
}

// Gallery choice is local to this tab. Ignore stale responses after a switch.
const switches = document.querySelectorAll('[data-lib]')
async function selectGallery(key) {
  const seq = ++request
  collection = key
  loading = true
  $('#go').disabled = true
  photos = []
  reset()
  $('small').textContent = '正在加载图库…'
  switches.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.lib === key)))
  const examples = key === 'demo' ? ['a panda','ice cream','a vintage car'] : ['a red fox','a pizza','black headphones']
  $('#q').placeholder = '用英文描述一张图片，例如 '+examples[0]
  document.querySelectorAll('#examples button').forEach((b,i)=>b.textContent=examples[i])
  try {
    const response = await fetch('/gallery?collection='+key)
    if(!response.ok) throw Error()
    const rows = await response.json()
    if(seq !== request) return
    photos = rows
    show(photos)
    loading = false
    $('#go').disabled = false
  } catch {
    if(seq === request) {
      $('small').textContent = ''
      $('[role=status]').textContent = '图库加载失败，请点击图库重试'
    }
  }
}
switches.forEach(b=>b.onclick=()=>selectGallery(b.dataset.lib))
selectGallery('demo')
