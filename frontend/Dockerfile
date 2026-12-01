FROM node:22-alpine AS build
WORKDIR /ui
COPY frontend/ .
RUN npm install --no-audit --no-fund && npm test && npm run build
FROM nginx:stable-alpine
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /ui/dist /usr/share/nginx/html
