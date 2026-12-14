(root,request,ready,assets)=>{
 const $=id=>root.querySelector('#'+id), {samples,icons}=assets
 const node=(tag,txt='',cls='')=>{const el=document.createElement(tag);el.textContent=txt;el.className=cls;return el}
 const icon=(el,key)=>el.insertAdjacentHTML('afterbegin',icons[key]||'')
 root.querySelectorAll('[data-i]').forEach(el=>icon(el,el.dataset.i))
 const modes={
 closed:['Closed','book','Chỉ dựa vào ảnh và kiến thức sẵn có của mô hình.'],
 b1:['RAG','book-open-text','Tìm tư liệu liên quan đến ảnh và câu hỏi để bổ sung thông tin.'],
 b2:['RAG + Entity','waypoints','Ưu tiên tư liệu về người, địa danh và sự vật có trong ảnh.'],
 b3:['Graph + Entity','network','Tìm tư liệu qua các thực thể và mối liên hệ giữa chúng.']}
 let idx=0, rrf=false, mode='b2', photo=samples[0], version=0, history=[], busy=false, suggestion=0
 const q=$('question'),dialog=root.querySelector('dialog'),content=$('content')
 const state=txt=>$('state').textContent=txt
 const change=()=>{version++;$('response').hidden=true;if(!busy)state('');$('count').textContent=q.value.length+' / 500';updateCompare()}
 const labelFor=e=>modes[e.mode][0]+(e.rrf?' · RRF ( Jina + Q3 )':'')
 const matches=()=>Object.keys(modes).flatMap(key=>[false,true].map(flag=>history.find(h=>h.photo===photo&&h.mode===key&&h.rrf===flag&&h.question===q.value.trim()))).filter(Boolean)
 function updateCompare(){
  const n=matches().length
  $('compare').hidden=n<2
  $('compare').textContent='So sánh '+n+' lựa chọn'
 }
 const prompt=txt=>{q.value=txt;change()}
 q.oninput=change
 const choose=key=>{
  mode=key
  for(const el of $('modes').children)el.setAttribute('aria-pressed',String(el.dataset.key===mode))
  $('detail').textContent=modes[mode][2]
  $('rrf').setAttribute('aria-checked',String(rrf))
  $('retrievalHint').textContent=mode==='closed'
   ?(rrf?'Chỉ hiện tư liệu đối chiếu. Mô hình vẫn tự trả lời.':'Bật để xem tư liệu riêng sau khi trả lời.')
   :(rrf?'Kết hợp thứ hạng của Jina và Q3.':'Đang dùng Jina và BM25.')
  change()
 }
 for(const [key,[name,ic]] of Object.entries(modes)){
  const el=node('button',name);el.dataset.key=key;icon(el,ic);el.onclick=()=>choose(key);$('modes').append(el)
 }
 $('rrf').onclick=()=>{rrf=!rrf;choose(mode)}
 const picture=p=>{const img=node('img');img.src=p.src;img.alt=p.title;return img}
 function show(p){
  photo=p;idx=samples.indexOf(p);suggestion=0
  $('current').src=p.src;$('current').alt=p.title;$('title').textContent=p.title
  root.querySelector('.scene').classList.toggle('custom',idx<0)
  prompt(p.question||'')
  $('strip').replaceChildren()
  const start=idx<5?0:Math.min(idx-2,samples.length-5)
  samples.slice(start,start+5).forEach(item=>{
   const b=node('button','',item===p?'selected':'')
   b.title=item.title;b.append(picture(item));b.onclick=()=>show(item);$('strip').append(b)
  })
  const b=node('button','','more');b.setAttribute('aria-label','Xem tất cả ảnh')
  b.append(picture(samples[(start+5)%samples.length]),node('span','+'+(samples.length-5)));b.onclick=gallery;$('strip').append(b)
 }
 const open=(title,...children)=>{
  $('dlgtitle').textContent=title;content.replaceChildren(...children);dialog.showModal();dialog.scrollTop=0
 }
 $('close').onclick=()=>dialog.close()
 dialog.onclick=e=>{if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close()}}
 function gallery(){
  const tiles=node('div','','tiles')
  for(const item of samples){
   const b=node('button');b.append(picture(item),node('span',item.title));b.onclick=()=>{show(item);dialog.close()};tiles.append(b)
  }
  open('Thư viện ảnh',tiles)
 }
 $('gallery').onclick=gallery
 $('home').onclick=()=>{rrf=false;show(samples[0]);choose('b2')}
 $('talk').onclick=()=>q.focus()
 $('zoom').onclick=()=>{const img=picture(photo);img.className='full';open(photo.title,img)}
 $('next').onclick=()=>show(samples[(idx+1)%samples.length])
 $('prev').onclick=()=>show(samples[((idx<0?0:idx)+samples.length-1)%samples.length])
 $('suggest').onclick=()=>{
  const opts=[photo.question||'Trong ảnh có những gì?', 'Hình ảnh này gắn với nét văn hóa nào của Việt Nam?', 'Chi tiết nào trong ảnh giúp nhận biết điều đó?', 'Hãy mô tả những điểm nổi bật trong ảnh.']
  suggestion=q.value.trim()?(suggestion+1)%opts.length:0;prompt(opts[suggestion]);q.focus()
 }
 $('help').onclick=$('explain').onclick=()=>{
  const body=node('div')
  body.append(node('p','Chọn ảnh mẫu hoặc tải ảnh JPG, PNG, WebP tối đa 12 MB. Nhập câu hỏi, chọn chế độ rồi nhấn Gửi câu hỏi. Bạn có thể giữ nguyên ảnh và câu hỏi để thử chế độ khác.'))
  for(const [label,,description] of Object.values(modes))body.append(node('h3',label),node('p',description))
  body.append(node('p','Ảnh và câu hỏi được gửi đến máy chủ để tạo câu trả lời. Tránh tải ảnh chứa thông tin riêng tư. Lịch sử chỉ giữ 10 lượt gần nhất trong trang này. Hãy kiểm tra lại thông tin từ mô hình trước khi sử dụng.'))
  body.append(node('h3','RRF ( Jina + Q3 )'),node('p','Bật để thay BM25 bằng Q3 khi kết hợp kết quả với Jina. Chế độ trả lời và mô hình sinh được giữ nguyên. Với Closed, tư liệu chỉ dùng để đối chiếu.'))
  const credits=samples.filter(x=>x.credit)
  if(credits.length){
   body.append(node('h3','Ảnh từ Wikimedia Commons'))
   for(const {title,credit:c} of credits){
    const row=node('p'),link=node('a',title)
    link.href=c.url;link.target='_blank';link.rel='noopener noreferrer';row.append(link)
    if(c.author)row.append(' · '+c.author)
    const license=node('a',c.license)
    license.href=c.license_url||c.url;license.target='_blank';license.rel='noopener noreferrer'
    row.append(' · ',license);body.append(row)
   }
  }
  open('Hướng dẫn',body)
 }
 $('credits').onclick=$('help').onclick
 $('upload').onclick=()=>$('picker').click()
 async function load(file){
  if(!file)return
  if(!['image/jpeg','image/png','image/webp'].includes(file.type)||file.size>12582912)return state('Hãy chọn ảnh JPG, PNG hoặc WebP tối đa 12 MB.')
  const reader=new FileReader()
  reader.onerror=()=>state('Không thể đọc tệp ảnh.')
  reader.onload=async()=>{
   const img=new Image();img.src=reader.result
   try{await img.decode();if(img.width*img.height>24000000)return state('Hãy chọn ảnh tối đa 24 megapixel.')}
   catch{return state('Không thể đọc ảnh. Hãy chọn tệp khác.')}
   show({src:reader.result,title:'Ảnh của bạn'});q.focus()
  }
  reader.readAsDataURL(file)
 }
 $('picker').onchange=e=>{load(e.target.files[0]);e.target.value=''}
 const frame=root.querySelector('.photo')
 frame.ondragover=e=>e.preventDefault()
 frame.ondrop=e=>{e.preventDefault();load(e.dataTransfer.files[0])}
 function restore(item){
  dialog.close();rrf=item.rrf;show(item.photo);choose(item.mode);prompt(item.question);render(item)
 }
 $('compare').onclick=()=>{
  const list=node('div','','comparison')
  list.append(node('p',q.value.trim()))
  for(const item of matches()){
   const row=node('button')
   row.append(node('strong',labelFor(item)),node('span',item.answer))
   icon(row,'chevron-right');row.onclick=()=>restore(item);list.append(row)
  }
  open('So sánh câu trả lời',list)
 }
 function render(item){
  const box=$('response');box.hidden=false
  const head=node('div','','heading')
  head.append(node('h2','Câu trả lời'),node('span',labelFor(item),'method'))
  box.replaceChildren(head,node('p',item.answer,'answer'))
  const refs=node('details','','refs')
  refs.append(node('summary',(item.mode==='closed'?'Đối chiếu riêng, ngoài câu trả lời (':'Tư liệu truy xuất (')+item.sources.length+')'))
  if(item.sources.length)box.append(refs)
  item.sources.forEach((source,i)=>{
   const d=node('details');d.append(node('summary','Đoạn '+(i+1)+' · '+source.text.slice(0,74)+(source.text.length>74?'…':'')),node('p',source.text))
   if(source.url&&source.url.startsWith('https://')){
    const a=node('a','Đọc bài gốc ↗');a.href=source.url;a.target='_blank';a.rel='noopener noreferrer';d.append(a)
   }
   refs.append(d)
  })
  box.scrollIntoView({block:'nearest',behavior:'smooth'})
 }
 $('history').onclick=()=>{
  const body=node('div')
  if(!history.length)body.append(node('p','Chưa có câu trả lời trong phiên này.'))
  else{
   const clear=node('button','Xóa lịch sử','minor')
   clear.onclick=()=>{history=[];dialog.close();change();$('response').replaceChildren()};body.append(clear)
  }
  for(const entry of history){
   const b=node('button',entry.question);b.onclick=()=>restore(entry)
   const rec=node('div','','record');rec.append(node('strong',entry.photo.title+' · '+labelFor(entry)),b,node('span',entry.answer));body.append(rec)
  }
  open('Lịch sử hỏi đáp',body)
 }
 $('submit').onclick=async()=>{
  if(busy)return
  if(!q.value.trim()){state('Hãy nhập câu hỏi về ảnh.');q.focus();return}
  if(!ready)return state('Bản xem trước chưa kết nối GPU. Mở trang Nét Việt đang kết nối máy chủ để hỏi trực tiếp.')
  const sent=version, entry={question:q.value.trim(),mode,rrf,photo}
  busy=true;$('response').hidden=true;$('submit').disabled=true
  $('submit').setAttribute('aria-busy','true')
  $('submit').querySelector('span').textContent='Đang trả lời…'
  const started=Date.now(),label=labelFor(entry)
  function progress(){
   const seconds=Math.floor((Date.now()-started)/1000)
   state(seconds<8?'Đang xử lý bằng '+label+'…':'Đã chờ '+seconds+' giây. Sau thời gian nghỉ, máy chủ cần nạp lại mô hình. Bạn cứ giữ trang này mở.')
  }
  progress()
  const ticker=setInterval(progress,1000)
  try{
   const data=photo.useOriginal?{sample:photo.id}:{image:photo.src}
   const result=await request({...data,mode:entry.mode,rrf:entry.rrf,question:entry.question})
   if(result.error)return state(result.error)
   if(result.mode!==entry.mode||result.rrf!==entry.rrf||result.used_evidence!==(entry.mode!=='closed')||!result.answer)throw Error()
   Object.assign(entry,result);history.unshift(entry);history.length=Math.min(history.length,10);updateCompare()
   if(version===sent){state('');render(entry)}
   else state('Câu trả lời trước đã được lưu trong Lịch sử.')
  }catch{state('Mất kết nối với phiên xử lý. Hãy kiểm tra phiên rồi thử lại.')}
  finally{clearInterval(ticker);busy=false;$('submit').disabled=false;$('submit').removeAttribute('aria-busy');$('submit').querySelector('span').textContent='Gửi câu hỏi'}
 }
 q.onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))$('submit').click()}
 show(photo);choose(mode)
}
