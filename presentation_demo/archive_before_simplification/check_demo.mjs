import {chromium} from 'playwright';
import {writeFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.dirname(fileURLToPath(import.meta.url));
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader']});
const errors=[];const checks=[];
const page=await browser.newPage({viewport:{width:1440,height:1000}});
page.on('pageerror',e=>{errors.push(e.message);console.error(e.stack);});page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text());}});
const check=(name,value)=>{checks.push({name,passed:!!value});if(!value)throw Error(name);};
try{
  await page.goto('http://127.0.0.1:8765');await page.waitForFunction(()=>window.aneumoDemo);await page.waitForTimeout(800);
  check('Live control is enabled on the local server',await page.locator('#live').isEnabled());
  await page.locator('#rotate').click();await page.screenshot({path:path.join(root,'output/prediction-preview.png'),fullPage:true});
  for(const mode of ['geometry','reference','error','compare']){
    await page.locator(`[data-mode="${mode}"]`).click();await page.waitForTimeout(200);
    check('View '+mode+' selected',await page.locator(`[data-mode="${mode}"]`).getAttribute('aria-selected')==='true');
    await page.screenshot({path:path.join(root,`output/${mode}-preview.png`),fullPage:true});
  }
  check('Compare shows both scenes',await page.locator('#viewB').isVisible());
  const before=await page.evaluate(()=>window.aneumoDemo.views[0].camera.position.toArray());
  await page.mouse.move(350,450);await page.mouse.down();await page.mouse.move(440,510,{steps:8});await page.mouse.up();await page.waitForTimeout(500);
  const cameras=await page.evaluate(()=>window.aneumoDemo.views.map(v=>v.camera.position.toArray()));
  check('Dragging changes the view',JSON.stringify(before)!==JSON.stringify(cameras[0]));
  check('Comparison camera angles stay synchronized',cameras[0].every((v,i)=>Math.abs(v-cameras[1][i])<1e-6));
  await page.locator('#pause').click();const time=await page.evaluate(()=>window.aneumoDemo.state.time);await page.waitForTimeout(200);
  check('Pause actually stops the animation',await page.evaluate(t=>window.aneumoDemo.state.time===t,time));
  for(const id of ['1005','3967','4698']){
    await page.selectOption('#caseSelect',id);check('Case '+id+' loads',await page.evaluate(id=>window.aneumoDemo.state.case.id===id,id));
  }
  await page.selectOption('#caseSelect','3967');
  await page.locator('#live').click();check('Case changes blocked during inference',await page.locator('#caseSelect').isDisabled());
  await page.waitForFunction(()=>document.querySelector('#sourceBadge').textContent.includes('Fresh model prediction'),{},{timeout:180000});
  check('Live forward pass returns a new field',await page.evaluate(()=>window.aneumoDemo.state.live));
  check('Measured CPU runtime is visible',(await page.locator('#runtime').innerText()).includes('Actual model inference:'));
  await page.screenshot({path:path.join(root,'output/live-prediction-preview.png'),fullPage:true});
  const runtime=await page.locator('#runtime').innerText();
  await page.selectOption('#caseSelect','1005');await page.selectOption('#caseSelect','4698');
  check('Switching cases restores the saved-mode label',(await page.locator('#sourceBadge').innerText()).includes('Saved prediction'));
  await page.locator('#detailsButton').click();check('Provenance dialog opens',await page.locator('#details').isVisible());await page.locator('#closeDetails').click();
  await page.setViewportSize({width:390,height:844});await page.waitForTimeout(200);
  check('Mobile has no horizontal overflow',await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.screenshot({path:path.join(root,'output/mobile-preview.png'),fullPage:true});
  const offline=await browser.newPage({viewport:{width:1440,height:1000}});const requests=[];offline.on('request',r=>requests.push(r.url()));offline.on('pageerror',e=>errors.push(e.message));
  await offline.goto('file://'+path.join(root,'Aneumo_Interactive_Demo.html'));await offline.waitForFunction(()=>window.aneumoDemo,{},{timeout:15000});
  check('Offline file runs without network resources',requests.every(u=>!/^https?:/.test(u)));
  check('Offline inference button does not pretend to run a model',await offline.locator('#live').isDisabled());
  await offline.locator('[data-mode="error"]').click();await offline.waitForTimeout(200);
  check('No browser errors',errors.length===0);
  writeFileSync(path.join(root,'output/browser-checks.json'),JSON.stringify({checks,errors,runtime},null,2));
  console.log(JSON.stringify({checks:checks.length,errors,runtime}));
}finally{await browser.close();}
