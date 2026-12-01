import Manual from './Manual'
import { createRoot } from 'react-dom/client'
import App from './App'
import './style.css'

const manual = new URLSearchParams(location.search).get('manual')
createRoot(document.getElementById('root')!).render(manual === null ? <App /> : <Manual filename={manual} />)
